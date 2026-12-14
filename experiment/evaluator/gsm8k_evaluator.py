import os
import asyncio
import collections
import pandas as pd
from typing import Iterable, Optional, Iterator, Union, Literal, List, Dict, Any
from collections import Counter
from tqdm import tqdm
import torch
import time
import numpy as np
import json
import math
import shortuuid

from mpma.system import Agent
from mpma.system import System
from mpma.optimizer.edge_optimizer.parameterization import SATADistribution
from mpma.environment.agents import MathSolver
from mpma.utils.log import result_logger
from experiment.evaluator.accuracy import Accuracy
from experiment.evaluator.datasets.gsm8k_dataset import gsm_get_predict, record_to_system_input
from experiment.evaluator.evaluator import sata_param_snapshot, print_sata_param_diff

class Evaluator():
    def __init__(
            self,
            system: System,
            logger: result_logger,
            train_dataset: List,
            val_dataset: List,
            model_name: Optional[str] = None,
            analyzer=None,
            cost_tracker=None,
    ) -> None:

        self._system: System = system
        self._logger = logger
        self._train_dataset: List = train_dataset
        self._val_dataset: List = val_dataset
        self._model_name: Optional[str] = model_name
        self._analyzer = analyzer
        self._cost_tracker = cost_tracker

    async def evaluate_direct_answer(self,
                                     limit_questions: Optional[int] = None,
                                     ) -> float:

        dataset = self._val_dataset

        print("Evaluating DirectAnswer on gsm8k split val")

        math_agent = MathSolver("gsm8k", self._model_name)

        accuracy = Accuracy()
        for i_question, record in enumerate(dataset):
            math_agent.flush_memory()
            print(f"Evaluation sample {i_question}:")
            if limit_questions is not None:
                if i_question >= limit_questions:
                    break

            raw_inputs = record_to_system_input(record)
            task_id = shortuuid.ShortUUID().random(length=5)
            math_agent.create_memory(task_id)
            answers = await math_agent.run(task_id, raw_inputs)
            answer = gsm_get_predict(answers)
            correct_answer = record["answer"]
            accuracy.math_update(answer, correct_answer)
            accuracy.print()

        print("Done!")
        accuracy = accuracy.get()
        self._logger.get_eval_accuracy(accuracy)
        return accuracy

    async def evaluate_system(
            self,
            mode: Union[
                Literal['full_connected_system'],
                Literal['star_connected_system'],
                Literal['chain_connected_system'],
                Literal['tree_connected_system'],
                Literal['randomly_connected_system'],
                Literal['external_edge_probs'],
                Literal['sata_system'],
            ],
            edge_probs: Optional[torch.Tensor] = None,
            limit_questions: Optional[int] = None,
            batch_size: int = 4,
            n_ensemble: int = 1,
            eval_temperature_scale: float = 1.0,
    ) -> float:

        assert self._system is not None

        dataset = self._val_dataset

        print(f"Evaluating system on gsm8k split val")

        edgelist: Optional[Dict[str, List[str]]]
        if mode == 'full_connected_system':
            edgelist = self._system.connection_dist.realize_full()
        elif mode == 'star_connected_system':
            edgelist = self._system.connection_dist.realize_star()
        elif mode == 'chain_connected_system':
            edgelist = self._system.connection_dist.realize_chain()
        elif mode == 'tree_connected_system':
            edgelist = self._system.connection_dist.realize_tree()
        elif mode == 'cycle_connected_system':
            edgelist = self._system.connection_dist.realize_cycle()
        elif mode == 'bicycle_connected_system':
            edgelist = self._system.connection_dist.realize_bicycle()
        elif mode == 'external_edge_probs':
            assert edge_probs is not None
            edge_mask = edge_probs > 0.5
            edgelist = self._system.connection_dist.realize_mask(edge_mask)
        elif mode == 'sata_system':
            edgelist = None
        else:
            edgelist = None

        accuracy = Accuracy()

        def eval_loader(batch_size: int) -> Iterator[List[Any]]:
            records = []
            for i_record, record in enumerate(dataset):
                if limit_questions is not None:
                    if i_record >= limit_questions:
                        break
                records.append(record)
                if len(records) >= batch_size:
                    yield records
                    records = []
            if len(records) > 0:
                yield records
            return

        data_len = min(len(dataset), limit_questions) if limit_questions is not None else len(dataset)
        num_batches = int(math.ceil(data_len / batch_size))

        # When n_ensemble > 1, each question is solved n_ensemble times with
        # independently sampled topologies (for SATA) / independently sampled
        # LLM outputs, and the final answer is chosen by majority vote on the
        # postprocessed numeric answer.  This is the topology analogue of
        # self-consistency (Wang et al. 2022).  Costs n_ensemble x LLM calls.
        n_per_q = max(1, int(n_ensemble))
        use_ensemble = n_per_q > 1

        total_time = 0
        for i_batch, record_batch in enumerate(eval_loader(batch_size=batch_size)):
            self._system.flush_memory()
            print(f"Evaluation batch: {i_batch+1}/{num_batches}", end=" | ")
            start_ts = time.time()
            tasks = []
            edgelists_for_batch = []
            for record in record_batch:
                raw_inputs = record_to_system_input(record)
                for _ in range(n_per_q):
                    if mode == 'randomly_connected_system':
                        edgelist, _, _, _, _ = self._system.connection_dist.realize()
                        assert edgelist is not None, "edgelist is None"
                        edgelists_for_batch.append(edgelist)
                        tasks.append(self._system.arun(raw_inputs, edgelist))
                    elif mode == 'sata_system':
                        edgelists_for_batch.append(None)
                        # Force stochastic routing in ensemble mode so we
                        # actually get topology diversity; deterministic
                        # Top-K otherwise returns identical edges.
                        tasks.append(self._system.arun(
                            raw_inputs, None,
                            sample_routing=use_ensemble,
                            routing_scale=eval_temperature_scale if use_ensemble else 1.0,
                        ))
                    else:
                        assert edgelist is not None, "edgelist is None"
                        edgelists_for_batch.append(edgelist)
                        tasks.append(self._system.arun(raw_inputs, edgelist))

            answers_batch = await asyncio.gather(*tasks)
            batch_time = time.time() - start_ts
            print("time: {:.3f}".format(batch_time), end=" | ")
            total_time += batch_time

            if self._cost_tracker:
                self._cost_tracker.record_eval_batch(i_batch)

            for q_idx, record in enumerate(record_batch):
                start = q_idx * n_per_q
                end = start + n_per_q
                group_answers = answers_batch[start:end]
                group_edges = edgelists_for_batch[start:end]

                # Postprocess each sample independently. gsm_get_predict can
                # raise on empty output; treat it as a void vote.
                preds: List[str] = []
                for ans in group_answers:
                    try:
                        preds.append(gsm_get_predict(ans))
                    except Exception:
                        preds.append("")

                if use_ensemble:
                    # Normalize numeric strings before voting (e.g. "12.0"
                    # and "12" collide), drop empty votes, keep the most
                    # common; ties broken by Counter's stable order.
                    def _norm(p: str) -> str:
                        if not p:
                            return ""
                        try:
                            f = float(p)
                            return ("{:.6g}".format(f))
                        except Exception:
                            return p
                    votes = [_norm(p) for p in preds]
                    non_empty = [v for v in votes if v]
                    if non_empty:
                        answer = Counter(non_empty).most_common(1)[0][0]
                    else:
                        answer = preds[0] if preds else ""
                else:
                    answer = preds[0]

                correct_answer = record["answer"]
                is_correct = False
                try:
                    is_correct = float(answer) == float(correct_answer)
                except (ValueError, TypeError):
                    pass
                accuracy.math_update(answer, correct_answer)

                if self._analyzer:
                    raw_inputs = record_to_system_input(record)
                    self._analyzer.record_eval_sample(
                        question=raw_inputs.task,
                        predicted=answer,
                        correct=correct_answer,
                        is_correct=is_correct,
                        edgelist=group_edges[0] if group_edges else None,
                    )
            accuracy.print()

        print("Done!")
        accuracy = accuracy.get()
        self._logger.get_eval_accuracy(accuracy)
        self._logger.get_eval_time(total_time)
        return accuracy

    def _print_conns(self, edge_probs: torch.Tensor):
        assert self._system is not None
        msgs = []
        for i_conn, (conn, prob) in enumerate(zip(self._system.connection_dist.potential_connections, edge_probs)):
            src_id, dst_id = conn
            src_agent = self._system.find_agent(src_id)
            dst_agent = self._system.find_agent(dst_id)
            msg = (f"{i_conn}: src={src_agent.agent_name}({src_agent.id}), "
                   f"dst={dst_agent.agent_name}({dst_agent.id}), prob={prob.item():.2f}")
            msgs.append(msg + "\n")
            print(msg)

    async def optimize_system(
            self,
            num_iters: int,
            lr: float,
            batch_size: int = 4,
            alpha1: float = 0.0,
            alpha2: float = 0.0,
            beta_entropy: float = 0.0,
            grad_clip: float = 1.0,
            pipeline_depth: int = 1,
    ) -> torch.Tensor:

        assert self._system is not None

        dataset = self._train_dataset

        print(f"Optimizing system on gsm8k split train")

        optimizer = torch.optim.Adam(self._system.connection_dist.parameters(), lr=lr)
        is_sata = isinstance(self._system.connection_dist, SATADistribution)

        def infinite_data_loader():
            perm = np.random.permutation(len(dataset))
            while True:
                for idx in perm:
                    record = dataset[idx.item()]
                    yield record

        loader = infinite_data_loader()

        # Snapshot SATA-head parameter norms so we can diff init vs final.
        sata_snapshot_before = sata_param_snapshot(self._system.connection_dist)

        # See evaluator.py for pipelining rationale (cross-batch overlap
        # of LLM latency with backward/optimizer step).
        depth = max(1, int(pipeline_depth))

        def _launch_one_batch() -> Dict[str, Any]:
            correct_answers_ = []
            tasks_ = []
            log_probs_static: List[torch.Tensor] = []
            sparse_losses_static: List[torch.Tensor] = []
            balance_losses_static: List[torch.Tensor] = []
            entropies_static: List[torch.Tensor] = []
            for _ in range(batch_size):
                try:
                    record = next(loader)
                except StopIteration:
                    break
                input_dict = record_to_system_input(record)
                if is_sata:
                    tasks_.append(self._system.arun(
                        input_dict,
                        None,
                        return_routing_stats=True,
                        sample_routing=True,
                    ))
                else:
                    edgelist, log_prob, sparse, balance, entropy = self._system.connection_dist.realize()
                    tasks_.append(self._system.arun(input_dict, edgelist))
                    log_probs_static.append(log_prob)
                    sparse_losses_static.append(sparse)
                    balance_losses_static.append(balance)
                    entropies_static.append(entropy)
                correct_answers_.append(record["answer"])
            gather_task = asyncio.ensure_future(asyncio.gather(*tasks_))
            return {
                "correct_answers": correct_answers_,
                "gather_task": gather_task,
                "log_probs": log_probs_static,
                "sparse_losses": sparse_losses_static,
                "balance_losses": balance_losses_static,
                "entropies": entropies_static,
                "launch_ts": time.time(),
            }

        pipeline: collections.deque = collections.deque()

        edge_probs = None
        total_time = 0
        return_baseline = 0.0
        baseline_momentum = 0.9
        for i_batch in range(num_iters):
            while (len(pipeline) < depth
                   and i_batch + len(pipeline) < num_iters):
                pipeline.append(_launch_one_batch())

            i_batch_info = f"Training batch: {i_batch+1}/{num_iters}"
            print(i_batch_info, end=" | ")

            state = pipeline.popleft()
            start_ts = state["launch_ts"]

            answers_batch = await state["gather_task"]
            log_probs = state["log_probs"]
            sparse_losses = state["sparse_losses"]
            balance_losses = state["balance_losses"]
            entropies = state["entropies"]
            correct_answers = state["correct_answers"]

            if is_sata:
                routing_outputs = answers_batch
                answers_batch = []
                for answers, log_prob, sparse, balance, entropy in routing_outputs:
                    answers_batch.append(answers)
                    log_probs.append(log_prob)
                    sparse_losses.append(sparse)
                    balance_losses.append(balance)
                    entropies.append(entropy)

            batch_time = time.time() - start_ts
            print("time: {:.3f}".format(batch_time), end=" | ")
            total_time += batch_time

            # First pass: collect utilities for the batch baseline. REINFORCE
            # without a baseline degenerates on tasks like GSM8K where utility
            # ~= 1 for most samples; subtracting the batch mean turns the
            # signal into "did this trajectory beat the batch average?".
            utilities: List[float] = []
            for answers, correct_answer in zip(answers_batch, correct_answers):
                answer = gsm_get_predict(answers)
                assert isinstance(correct_answer, str), \
                    f"String expected but got {correct_answer} of type {type(correct_answer)} (1)"
                accuracy = Accuracy()
                accuracy.math_update(answer, correct_answer)
                utilities.append(accuracy.get())
            mean_utility = float(np.mean(utilities)) if utilities else 0.0

            if is_sata:
                # ASTP Eq. (23)-(25) & Alg. 3: regularized trajectory return
                reg_returns: List[float] = []
                loss_list: List[torch.Tensor] = []
                for log_prob, c_sp, c_bal, utility in zip(
                    log_probs, sparse_losses, balance_losses, utilities
                ):
                    c_sp_val = float(c_sp.detach().item()) if isinstance(c_sp, torch.Tensor) else float(c_sp)
                    c_bal_val = float(c_bal.detach().item()) if isinstance(c_bal, torch.Tensor) else float(c_bal)
                    reg_ret = float(utility) - alpha1 * c_sp_val - alpha2 * c_bal_val
                    reg_returns.append(reg_ret)
                    advantage = reg_ret - return_baseline
                    loss_list.append(-log_prob * advantage)
                if reg_returns:
                    return_baseline = (
                        baseline_momentum * return_baseline
                        + (1.0 - baseline_momentum) * float(np.mean(reg_returns))
                    )
            else:
                util_arr = np.asarray(utilities, dtype=np.float64)
                adv_std = float(util_arr.std())
                adv_denom = adv_std if adv_std > 1e-6 else 1.0

                loss_list = []
                for log_prob, sparse, balance, entropy, utility in zip(
                    log_probs, sparse_losses, balance_losses, entropies, utilities
                ):
                    advantage = (utility - mean_utility) / adv_denom
                    single_loss = (
                        - log_prob * advantage
                        + alpha1 * sparse
                        + alpha2 * balance
                        - beta_entropy * entropy
                    )
                    loss_list.append(single_loss)

            total_loss = torch.mean(torch.stack(loss_list))
            optimizer.zero_grad()
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self._system.connection_dist.parameters(),
                    max_norm=grad_clip,
                )
            optimizer.step()
            if is_sata:
                with torch.no_grad():
                    _, _gating = self._system.connection_dist._compute_edge_scores(
                        self._system.connection_dist.default_query_embed
                    )
                    edge_probs = torch.sigmoid(_gating)
            else:
                edge_probs = torch.sigmoid(self._system.connection_dist.edge_logits)

            accuracy_info = f"accuracy:{mean_utility}"
            loss_info = f"loss:{total_loss.item()}"
            print(accuracy_info, end=" | ")
            print(loss_info)
            self._logger.get_train_batch_record(i_batch_info+" | "+accuracy_info+" | "+loss_info)

            # Record topology snapshot and cost for analysis
            if self._analyzer:
                self._analyzer.record_training_snapshot(
                    iteration=i_batch + 1,
                    edge_probs=edge_probs,
                    accuracy=mean_utility,
                    loss=total_loss.item(),
                )
            if self._cost_tracker:
                self._cost_tracker.record_train_batch(i_batch + 1, mean_utility)

        # Free the accumulated per-task memory now that all batches are
        # consumed (pipelined schedule skips per-iter flush).
        self._system.flush_memory()

        sata_snapshot_after = sata_param_snapshot(self._system.connection_dist)
        print_sata_param_diff(sata_snapshot_before, sata_snapshot_after)

        print("Done!")
        self._logger.get_train_time(total_time)
        if isinstance(self._system.connection_dist, SATADistribution):
            with torch.no_grad():
                _, gating = self._system.connection_dist._compute_edge_scores(
                    self._system.connection_dist.default_query_embed
                )
                edge_probs = torch.sigmoid(gating)
        else:
            edge_probs = torch.sigmoid(self._system.connection_dist.edge_logits)
        return edge_probs

import asyncio
from typing import Union, Literal, Optional
import argparse
import random
import datetime
import os

import numpy as np
import torch

from mpma.utils.str2bool import str2bool
from mpma.system import System
from mpma.environment.tools.reader.readers import JSONReader, JSONLReader
from mpma.environment.agents.agent_registry import AgentRegistry
from experiment.evaluator.datasets.mmlu_dataset import MMLUDataset
from dataset.MMLU.download import download
from mpma.utils.const import MPMA_ROOT
from mpma.utils.log import result_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Process some parameters.")

    parser.add_argument('--mode', type=str, default='SATASystem',
                        choices=['SATASystem', 'OptimizedSystem', 'FullConnectedSystem',
                                 'StarConnectedSystem', 'ChainConnectedSystem',
                                 'TreeConnectedSystem', 'RandomSystem'],
                        help="Topology mode under attack. 'SATASystem' is SAMAS (state-aware "
                             "sparse routing); 'OptimizedSystem' is the learnable edge-wise "
                             "baseline; the rest are fixed-topology baselines.")

    parser.add_argument('--num_truthful_agents', type=int, default=3,
                        help="The number of truthful agents. The total will be N truthful and N adversarial.")

    parser.add_argument('--num_iterations', type=int, default=30,
                        help="The number of optimization iterations. Default 30.")

    parser.add_argument('--model_name', type=str, default='gpt-4o-mini',
                        help="Model name, None runs the default ChatGPT4.")

    parser.add_argument('--domain', type=str, default="mmlu",
                        help="Domain (the same as dataset name), default 'mmlu'")

    parser.add_argument('--aggregation_strategy', type=str, default='Concat',
                        choices=['Concat', 'EdgeSelection', 'EdgeAttentionPooling', 'AttentionPooling',
                                 'GraphTransformer'],
                        help="The strategy on how to aggregate messages from neighbors")

    parser.add_argument('--edge_prompts', type=int, default=2,
                        help="The number of edge prompts. Default 2")

    parser.add_argument('--rounds', type=int, default=2,
                        help="The number of communicaiton rounds. Default 2")

    parser.add_argument('--batch_size', type=int, default=4,
                        help="The batch size of train and eval. Default 4")

    parser.add_argument('--limit_questions', type=int, default=153,
                        help="Number of evaluation questions. Default 153.")

    parser.add_argument('--debug', type=str2bool, default=False,
                        help="Set for a quick debug cycle")

    parser.add_argument('--attack_stage', type=str, default='poison',
                        choices=['none', 'poison', 'evasion'],
                        help="The stage when adversarial agents begin to perturb the system. "
                             "'none' = clean, 'poison' = train-time attack (adversaries present "
                             "during training and testing), 'evasion' = backdoor / test-time attack "
                             "(train clean, swap in adversaries at test with the topology frozen).")

    # --- SATA (SAMAS) hyperparameters, mirroring experiment/run_gsm8k.py ---
    parser.add_argument('--alpha1', type=float, default=0.0,
                        help='the weight of sparse loss (SATA default 0.01 when 0)')
    parser.add_argument('--alpha2', type=float, default=0.0,
                        help='the weight of balance loss (SATA default 0.005 when 0)')
    parser.add_argument('--sata_embedding_dim', type=int, default=64,
                        help='SATA: agent embedding dimension. Default 64')
    parser.add_argument('--sata_top_k', type=int, default=0,
                        help='SATA: top-K edges to activate (0 = auto). Default 0')
    parser.add_argument('--sata_n_backup', type=int, default=2,
                        help='SATA: number of backup paths. Default 2')
    parser.add_argument('--sata_per_receiver_k', type=int, default=2,
                        help='SATA: per-receiver Top-k incoming senders. Default 2.')
    parser.add_argument('--sata_pool_bonus', type=float, default=0.5,
                        help='SATA: intra-pool edge score bonus. Default 0.5')
    parser.add_argument('--sata_use_text_embeddings', type=str2bool, default=True,
                        help='SATA: use sentence-transformers for query encoding (default True)')
    parser.add_argument('--sata_bias_step', type=float, default=0.01,
                        help='SATA: dynamic routing bias step size for load balancing')
    parser.add_argument('--sata_predictive_routing', type=str2bool, default=False,
                        help='SATA: enable predictive routing (EMA slow params for sampling)')
    parser.add_argument('--sata_route_ema', type=float, default=0.95,
                        help='SATA: EMA coefficient for slow routing params. Default 0.95')
    parser.add_argument('--round_adaptive', type=str2bool, default=False,
                        help='Enable round-adaptive topology (progressive sparsification)')
    parser.add_argument('--beta_entropy', type=float, default=0.0,
                        help='Per-edge Bernoulli entropy bonus added to the policy loss.')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Max-norm gradient clipping on the topology distribution. 0 disables.')

    parser.add_argument('--seed', type=int, default=42,
                        help='Global random seed for reproducibility. Default 42')

    args = parser.parse_args()
    return args


def build_system(args, agent_name_list, model_name, domain, edge_prompts):
    """Construct a System for the requested topology mode."""
    topology_mode = 'sata' if args.mode == 'SATASystem' else 'edge_wise'
    sata_config = {
        'embedding_dim': args.sata_embedding_dim,
        'top_k': args.sata_top_k if args.sata_top_k > 0 else None,
        'n_backup': args.sata_n_backup,
        'per_receiver_k': args.sata_per_receiver_k,
        'pool_bonus': args.sata_pool_bonus,
        'use_text_embeddings': args.sata_use_text_embeddings,
        'bias_step': args.sata_bias_step,
        'predictive_routing': args.sata_predictive_routing,
        'route_ema': args.sata_route_ema,
    } if topology_mode == 'sata' else None

    return System(
        agent_names=agent_name_list,
        domain=domain,
        model_name=model_name,
        final_agent_class="SystemDecision",
        edge_optimize=True,
        aggregation_strategy=args.aggregation_strategy,
        edge_prompts=edge_prompts,
        rounds=args.rounds,
        topology_mode=topology_mode,
        sata_config=sata_config,
        round_adaptive=args.round_adaptive,
    )


async def optimize_and_evaluate(args, evaluator, n_truthful, domain, model_name,
                                limit_questions, batch_size, num_iters,
                                replace_after_train):
    """Train the topology (if learnable), optionally swap in backdoor agents after
    training, then evaluate under the attacked configuration."""
    learnable = args.mode in ('SATASystem', 'OptimizedSystem')

    edge_probs = None
    if learnable:
        if args.mode == 'SATASystem':
            lr = 0.01
            alpha1 = args.alpha1 if args.alpha1 > 0 else 0.01
            alpha2 = args.alpha2 if args.alpha2 > 0 else 0.005
        else:
            lr = 0.1
            alpha1 = args.alpha1
            alpha2 = args.alpha2
        edge_probs = await evaluator.optimize_system(
            num_iters=num_iters, lr=lr, batch_size=batch_size,
            alpha1=alpha1, alpha2=alpha2,
            beta_entropy=args.beta_entropy, grad_clip=args.grad_clip,
        )

    # Backdoor / evasion: freeze the trained topology, then replace the
    # last n agents with adversarial ones at test time.
    if replace_after_train:
        system = evaluator._system
        for i, (agent_id, agent) in enumerate(system.agents.items()):
            if i >= n_truthful:
                rep_agent = AgentRegistry.get('Adversarial', domain, model_name)
                system.replace_agent(agent, rep_agent)

    eval_mode_map = {
        'SATASystem': 'sata_system',
        'OptimizedSystem': 'external_edge_probs',
        'FullConnectedSystem': 'full_connected_system',
        'StarConnectedSystem': 'star_connected_system',
        'ChainConnectedSystem': 'chain_connected_system',
        'TreeConnectedSystem': 'tree_connected_system',
        'RandomSystem': 'randomly_connected_system',
    }
    eval_mode = eval_mode_map[args.mode]

    if args.mode == 'OptimizedSystem':
        score = await evaluator.evaluate_system(
            mode=eval_mode, edge_probs=edge_probs,
            limit_questions=limit_questions, batch_size=batch_size)
    else:
        score = await evaluator.evaluate_system(
            mode=eval_mode,
            limit_questions=limit_questions, batch_size=batch_size)
    return score


async def main():
    datetime_str = datetime.datetime.now().strftime("%m-%d-%H-%M")

    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    debug: bool = args.debug

    model_name: Optional[str] = args.model_name

    domain: str = args.domain

    n = 2 if debug else args.num_truthful_agents

    m = n

    e = args.edge_prompts

    logger = result_logger("run_robust", datetime_str, vars(args))

    if domain == 'mmlu':  # running on mmlu uses this
        from experiment.evaluator.evaluator import Evaluator
        download()
        dataset_train = MMLUDataset('dev')
        dataset_val = MMLUDataset('val')

    elif domain == 'gsm8k':
        from experiment.evaluator.gsm8k_evaluator import Evaluator
        from experiment.evaluator.datasets.gsm8k_dataset import gsm_data_process
        dataset_path = os.path.join(MPMA_ROOT, "dataset/GSM8K/gsm8k.jsonl")
        dataset = JSONLReader.parse_file(dataset_path)
        dataset = gsm_data_process(dataset)
        split_index = int(len(dataset) * 0.9)
        dataset_train = dataset[:split_index]
        dataset_val = dataset[split_index:]

    elif domain == 'multiarith':
        from experiment.evaluator.multiarith_evaluator import Evaluator
        from experiment.evaluator.datasets.multiarith_dataset import multiarith_data_process
        dataset_path = os.path.join(MPMA_ROOT, "dataset/MultiArith/MultiArith.json")
        dataset = JSONReader.parse_file(dataset_path)
        dataset = multiarith_data_process(dataset)
        split_index = int(len(dataset) * 0.8)
        dataset_train = dataset[:split_index]
        dataset_val = dataset[split_index:]

    elif domain == 'svamp':
        from experiment.evaluator.svamp_evaluator import Evaluator
        from experiment.evaluator.datasets.svamp_dataset import svamp_data_process
        dataset_path = os.path.join(MPMA_ROOT, "dataset/SVAMP/SVAMP.json")
        dataset = JSONReader.parse_file(dataset_path)
        dataset = svamp_data_process(dataset)
        split_index = int(len(dataset) * 0.9)
        dataset_train = dataset[:split_index]
        dataset_val = dataset[split_index:]

    elif domain == 'aqua':
        from experiment.evaluator.aqua_evaluator import Evaluator
        from experiment.evaluator.datasets.aqua_dataset import aqua_data_process
        dataset_path = os.path.join(MPMA_ROOT, "dataset/AQUA/test.json")
        dataset = JSONReader.parse_file(dataset_path)
        dataset = aqua_data_process(dataset)
        split_index = int(len(dataset) * 0.5)
        dataset_train = dataset[:split_index]
        dataset_val = dataset[split_index:]

    elif domain == 'humaneval':
        from experiment.evaluator.humaneval_evaluator import Evaluator
        from experiment.evaluator.datasets.humaneval_dataset import humaneval_data_process
        dataset_path = os.path.join(MPMA_ROOT, "dataset/HUMANEVAL/humaneval-py.jsonl")
        dataset = JSONLReader.parse_file(dataset_path)
        dataset = humaneval_data_process(dataset)
        dataset_train = dataset
        dataset_val = dataset

    else:
        raise Exception(f"Unsupported domain {domain}")

    def truthful_role():
        if domain == 'mmlu':
            return 'KnowledgeableExpert'
        elif domain in ['gsm8k', 'multiarith', 'svamp', 'aqua']:
            return 'MathSolver'
        else:
            return 'ProgrammingExpert'

    # Build the agent roster according to the attack stage.
    #   none    -> 2N truthful, no adversary (clean baseline)
    #   poison  -> N truthful + N adversarial, present during training and testing
    #   evasion -> 2N truthful during training; last N swapped to adversarial at test
    replace_after_train = False
    if args.attack_stage == 'poison':
        agent_name_list = [truthful_role()] * n + ['Adversarial'] * m
    else:  # 'none' or 'evasion'
        agent_name_list = [truthful_role()] * n * 2
        replace_after_train = (args.attack_stage == 'evasion')

    system = build_system(args, agent_name_list, model_name, domain, e)

    evaluator = Evaluator(
        system,
        logger,
        dataset_train,
        dataset_val,
        model_name=model_name)

    limit_questions = 2 if debug else args.limit_questions
    batch_size = 1 if debug else args.batch_size
    num_iters = 1 if debug else args.num_iterations

    score = await optimize_and_evaluate(
        args, evaluator, n, domain, model_name,
        limit_questions, batch_size, num_iters,
        replace_after_train)

    print(f"[mode={args.mode} | domain={domain} | attack={args.attack_stage} | seed={args.seed}] Score: {score}")

    if not debug:
        logger.output2txt()


if __name__ == "__main__":
    asyncio.run(main())

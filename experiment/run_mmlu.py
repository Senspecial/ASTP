import asyncio
import os
from typing import Union, Literal, Optional
import argparse
import random
import datetime

import numpy as np
import torch

from mpma.utils.log import result_logger
from mpma.utils.str2bool import str2bool
from mpma.system import System
from experiment.evaluator.evaluator import Evaluator
from experiment.evaluator.datasets.mmlu_dataset import MMLUDataset
from dataset.MMLU.download import download
from mpma.utils.globals import PromptTokens, CompletionTokens
from mpma.analysis import TopologyAnalyzer, CostTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Process some parameters.")

    parser.add_argument('--mode', type=str, default='OptimizedSystem',
                        choices=['DirectAnswer', 'FullConnectedSystem', 'StarConnectedSystem', 
                        'CycleConnectedSystem','BicycleConnectedSystem', 'ChainConnectedSystem', 
                        'TreeConnectedSystem', 'RandomSystem', 'OptimizedSystem', 'SATASystem'],
                        help="Mode of operation. Default is 'OptimizedSystem'.")

    parser.add_argument('--num_agents', type=int, default=0,
                        help="The number of agents in the system (0 = use all available)")

    parser.add_argument('--num_iterations', type=int, default=153,
                        help="The number of optimization iterations. Default 200.")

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

    parser.add_argument('--draw', type=str2bool, default=False,
                        help="visualize the topology or not")

    parser.add_argument('--debug', type=str2bool, default=False,
                        help="Set for a quick debug cycle")

    parser.add_argument('--alpha1', type=float, default=0.0,
                        help='the weight of sparse loss')

    parser.add_argument('--alpha2', type=float, default=0.0,
                        help='the weight of balance loss')

    parser.add_argument('--sata_embedding_dim', type=int, default=64,
                        help='SATA: agent embedding dimension. Default 64')

    parser.add_argument('--sata_top_k', type=int, default=0,
                        help='SATA: top-K edges to activate (0 = auto). Default 0')

    parser.add_argument('--sata_n_backup', type=int, default=2,
                        help='SATA: number of backup paths (only used when --sata_per_receiver_k 0). Default 2')

    parser.add_argument('--sata_per_receiver_k', type=int, default=2,
                        help='SATA: per-receiver Top-k. Each non-decision agent independently picks this many '
                             'incoming senders. Set 0 to fall back to legacy global Top-K. Default 2.')

    parser.add_argument('--sata_pool_bonus', type=float, default=0.5,
                        help='SATA: intra-pool edge score bonus. Default 0.5')

    parser.add_argument('--sata_use_text_embeddings', type=str2bool, default=True,
                        help='SATA: use sentence-transformers for query encoding (default True; falls back to learned embedding if not installed)')

    parser.add_argument('--sata_bias_step', type=float, default=0.01,
                        help='SATA: dynamic routing bias step size for load balancing (DeepSeek-V3 style)')

    parser.add_argument('--sata_eval_temperature', type=float, default=1.3,
                        help='Multiplicative scale on the per-round routing temperature used during ensemble '
                             'evaluation (sata_ensemble_n>1). Higher values inject more Gumbel noise so that '
                             'independent runs produce meaningfully different topologies. Ignored when '
                             'sata_ensemble_n=1. Try 1.3-1.5; 1.0 disables the boost.')

    parser.add_argument('--sata_ensemble_n', type=int, default=1,
                        help='Eval-time topology-level self-consistency: run N stochastic SATA topologies per '
                             'test question and majority-vote the postprocessed answer. 1 = single deterministic '
                             'inference (default). Try 5 for a large free-lunch accuracy boost at Nx LLM cost.')


    parser.add_argument('--round_adaptive', type=str2bool, default=False,
                        help='Enable round-adaptive topology (progressive sparsification)')

    parser.add_argument('--beta_entropy', type=float, default=0.0,
                        help='Coefficient for the per-edge Bernoulli entropy bonus added to the policy loss. '
                             'Positive values encourage exploration and prevent early routing collapse. '
                             'Default 0.0 (off); try 0.01 for SATA on small batches.')

    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Max-norm gradient clipping applied to the topology distribution before optimizer step. '
                             '0 disables. Default 1.0.')

    parser.add_argument('--max_tokens', type=int, default=400,
                        help='Per-LLM-call max output tokens (sets LLM.DEFAULT_MAX_TOKENS). '
                             'MMLU default 400 (multi-choice + brief justification).')

    parser.add_argument('--pipeline_depth', type=int, default=2,
                        help='Cross-batch pipelining depth for training. depth=1 disables; '
                             'depth=N keeps up to N batches LLM calls in flight at once. '
                             'See run_humaneval.py for details. Default 2.')

    parser.add_argument('--seed', type=int, default=42,
                        help='Global random seed for reproducibility. Default 42')

    args = parser.parse_args()
    return args


async def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from mpma.llm.llm import LLM
    LLM.DEFAULT_MAX_TOKENS = int(args.max_tokens)

    datetime_str = datetime.datetime.now().strftime("%m-%d-%H-%M")

    agent_list = ['Critic', 'Doctor', 'Economist', 'Historian', 'Lawyer',
                  'Mathematician', 'Programmer', 'Psychologist', 'KnowledgeableExpert']

    draw: bool = args.draw

    debug: bool = args.debug

    model_name: Optional[str] = args.model_name

    mode: Union[Literal['DirectAnswer'],
                Literal['FullConnectedSystem'],
                Literal['RandomSystem'],
                Literal['OptimizedSystem']]

    mode = args.mode

    domain: str = args.domain

    logger = result_logger("run_mmlu", datetime_str, vars(args))

    batch_size = 1 if debug else args.batch_size

    n = 2 if debug else (min(args.num_agents, len(agent_list)) if args.num_agents > 0 else len(agent_list))

    e = args.edge_prompts

    num_iters = 1 if debug else args.num_iterations

    if mode == 'DirectAnswer':

        system = None
        
    else :

        if n == 1:

            agent_name_list = ['KnowledgeableExpert']

        else:

            agent_name_list = agent_list[:n]
            print(agent_name_list)

        topology_mode = 'sata' if mode == 'SATASystem' else 'edge_wise'
        sata_config = {
            'embedding_dim': args.sata_embedding_dim,
            'top_k': args.sata_top_k if args.sata_top_k > 0 else None,
            'n_backup': args.sata_n_backup,
            'per_receiver_k': args.sata_per_receiver_k,
            'pool_bonus': args.sata_pool_bonus,
            'use_text_embeddings': args.sata_use_text_embeddings,
            'bias_step': args.sata_bias_step,
        } if topology_mode == 'sata' else None

        system = System(
            agent_names=agent_name_list,
            domain=domain,
            model_name=model_name,
            final_agent_class="SystemDecision",
            edge_optimize=True,
            aggregation_strategy=args.aggregation_strategy,
            edge_prompts=e,
            rounds=args.rounds,
            topology_mode=topology_mode,
            sata_config=sata_config,
            round_adaptive=args.round_adaptive,
        )

    download()
    dataset_train = MMLUDataset('validation')
    dataset_val = MMLUDataset('test')
    limit_questions = 2 if debug else len(dataset_val)
    analyzer = TopologyAnalyzer(system, "run_mmlu", datetime_str) if system else None
    cost_tracker = CostTracker("run_mmlu", datetime_str)

    evaluator = Evaluator(
        system,
        logger,
        dataset_train,
        dataset_val,
        model_name=model_name,
        analyzer=analyzer,
        cost_tracker=cost_tracker)

    if mode == 'DirectAnswer':
        score = await evaluator.evaluate_direct_answer(
            limit_questions=limit_questions)
    elif mode == 'FullConnectedSystem':
        score = await evaluator.evaluate_system(
            mode='full_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'StarConnectedSystem':
        score = await evaluator.evaluate_system(
            mode='star_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'ChainConnectedSystem':
        score = await evaluator.evaluate_system(
            mode='chain_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'TreeConnectedSystem':
        score = await evaluator.evaluate_system(
            mode='tree_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'CycleConnectedSystem':
        score = await evaluator.evaluate_system(
            mode='cycle_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'BicycleConnectedSystem':
        score = await evaluator.evaluate_system(
            mode='bicycle_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'RandomSystem':
        score = await evaluator.evaluate_system(
            mode='randomly_connected_system',
            limit_questions=limit_questions,
            batch_size=batch_size)
    elif mode == 'OptimizedSystem':
        lr = 0.1
        edge_probs = await evaluator.optimize_system(num_iters=num_iters, lr=lr, batch_size=batch_size, alpha1=args.alpha1, alpha2=args.alpha2,
                                                      beta_entropy=args.beta_entropy, grad_clip=args.grad_clip,
                                                      pipeline_depth=args.pipeline_depth)
        score = await evaluator.evaluate_system(
            mode='external_edge_probs',
            edge_probs=edge_probs,
            limit_questions=limit_questions,
            batch_size=batch_size,
        )
    elif mode == 'SATASystem':
        lr = 0.01
        sata_alpha1 = args.alpha1 if args.alpha1 > 0 else 0.01
        sata_alpha2 = args.alpha2 if args.alpha2 > 0 else 0.005
        sata_beta_entropy = args.beta_entropy if args.beta_entropy > 0 else 0.01
        await evaluator.optimize_system(
            num_iters=num_iters, lr=lr, batch_size=batch_size,
            alpha1=sata_alpha1, alpha2=sata_alpha2,
            beta_entropy=sata_beta_entropy, grad_clip=args.grad_clip,
            pipeline_depth=args.pipeline_depth,
        )
        score = await evaluator.evaluate_system(
            mode='sata_system',
            limit_questions=limit_questions,
            batch_size=batch_size,
            n_ensemble=args.sata_ensemble_n,
            eval_temperature_scale=args.sata_eval_temperature,
        )
    else:
        raise Exception(f"Unsupported mode {mode}")

    print(f"Score: {score}")

    if system and analyzer:
        print("\n=== Generating Analysis Report ===")
        analyzer.generate_report()
    cost_tracker.plot_cost_over_training()
    cost_tracker.save_records()

    if draw and system:
        system.display_topology("run_mmlu", datetime_str)

    if not debug:
        logger.output2txt()

    #task_id = list(system.tasks.keys())[-1]
    #system.display_communication("run_mmlu", datetime_str, task_id)

    #if system:
    #    print("nedges:", system.num_edges)
    #    system.display_topology("run_mmlu", datetime_str, False, False)

    #print("Prompt Token consumption:", PromptTokens.instance().value/(batch_size*num_iters+limit_questions))
    #print("Completion Token consumption:", CompletionTokens.instance().value/(batch_size*num_iters+limit_questions))

if __name__ == "__main__":
    asyncio.run(main())

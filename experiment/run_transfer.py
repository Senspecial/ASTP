"""
Cross-Task Topology Transfer Evaluation.

Train topology on a source dataset, then evaluate on target datasets
that share the same agent roles. Demonstrates that learned communication
structures generalize across tasks.

Usage:
    python experiment/run_transfer.py --source gsm8k --target svamp,multiarith
    python experiment/run_transfer.py --source gsm8k --target svamp --mode SATASystem
"""

import sys
import os
import argparse
import asyncio
import torch
import random
import datetime
import numpy as np

from mpma.system import System
from mpma.environment.tools.reader.readers import JSONLReader
from mpma.utils.str2bool import str2bool
from mpma.utils.log import result_logger
from mpma.utils.const import MPMA_ROOT
from mpma.analysis import TopologyAnalyzer, CostTracker

TASK_CONFIG = {
    'gsm8k': {
        'agents': ["Inspector", "MathSolver", "MathematicalAnalyst", "MathProgrammingExpert"],
        'dataset_path': "dataset/GSM8K/gsm8k.jsonl",
        'evaluator_module': 'experiment.evaluator.gsm8k_evaluator',
        'data_process_module': 'experiment.evaluator.datasets.gsm8k_dataset',
        'data_process_fn': 'gsm_data_process',
        'split_ratio': 0.9,
    },
    'svamp': {
        'agents': ["Inspector", "MathSolver", "MathematicalAnalyst", "MathProgrammingExpert"],
        'dataset_path': "dataset/SVAMP/SVAMP.json",
        'evaluator_module': 'experiment.evaluator.svamp_evaluator',
        'data_process_module': 'experiment.evaluator.datasets.svamp_dataset',
        'data_process_fn': 'svamp_data_process',
        'split_ratio': 0.9,
    },
    'multiarith': {
        'agents': ["Inspector", "MathSolver", "MathematicalAnalyst", "MathProgrammingExpert"],
        'dataset_path': "dataset/MultiArith/multiarith.json",
        'evaluator_module': 'experiment.evaluator.multiarith_evaluator',
        'data_process_module': 'experiment.evaluator.datasets.multiarith_dataset',
        'data_process_fn': 'multiarith_data_process',
        'split_ratio': 0.9,
    },
    'aqua': {
        'agents': ["Inspector", "MathSolver", "MathematicalAnalyst", "MathProgrammingExpert"],
        'dataset_path': "dataset/AQUA/test.json",
        'evaluator_module': 'experiment.evaluator.aqua_evaluator',
        'data_process_module': 'experiment.evaluator.datasets.aqua_dataset',
        'data_process_fn': 'aqua_data_process',
        'split_ratio': 0.9,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-task topology transfer evaluation")
    parser.add_argument('--source', type=str, default='gsm8k',
                        choices=list(TASK_CONFIG.keys()),
                        help="Source task to train topology on")
    parser.add_argument('--target', type=str, default='svamp',
                        help="Comma-separated target tasks for zero-shot transfer")
    parser.add_argument('--mode', type=str, default='OptimizedSystem',
                        choices=['OptimizedSystem', 'SATASystem'])
    parser.add_argument('--model_name', type=str, default='gpt-4o-mini')
    parser.add_argument('--num_iterations', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--edge_prompts', type=int, default=2)
    parser.add_argument('--debug', type=str2bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def load_evaluator(task_name, system, logger, model_name):
    """Dynamically load the evaluator and dataset for a given task."""
    import importlib
    config = TASK_CONFIG[task_name]

    data_mod = importlib.import_module(config['data_process_module'])
    data_fn = getattr(data_mod, config['data_process_fn'])

    evaluator_mod = importlib.import_module(config['evaluator_module'])
    EvaluatorClass = evaluator_mod.Evaluator

    dataset_path = os.path.join(MPMA_ROOT, config['dataset_path'])
    if dataset_path.endswith('.jsonl'):
        dataset = JSONLReader.parse_file(dataset_path)
    else:
        import json
        with open(dataset_path, 'r') as f:
            dataset = json.load(f)

    dataset = data_fn(dataset)
    split_idx = int(len(dataset) * config['split_ratio'])
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]

    return EvaluatorClass(system, logger, train_data, val_data, model_name=model_name), val_data


async def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    datetime_str = datetime.datetime.now().strftime("%m-%d-%H-%M")
    target_tasks = [t.strip() for t in args.target.split(',')]

    source_config = TASK_CONFIG[args.source]
    agent_list = source_config['agents']

    print(f"=== Cross-Task Transfer: {args.source} -> {target_tasks} ===\n")

    topology_mode = 'sata' if args.mode == 'SATASystem' else 'edge_wise'
    sata_config = {
        'embedding_dim': 64,
        'top_k': None,
        'n_backup': 2,
        'pool_bonus': 0.5,
        'use_text_embeddings': False,
    } if topology_mode == 'sata' else None

    system = System(
        agent_names=agent_list,
        domain=args.source,
        model_name=args.model_name,
        final_agent_class="SystemDecision",
        edge_optimize=True,
        aggregation_strategy='Concat',
        edge_prompts=args.edge_prompts,
        rounds=args.rounds,
        topology_mode=topology_mode,
        sata_config=sata_config,
    )

    # Phase 1: Train on source task
    print(f"\n--- Phase 1: Training on {args.source} ---")
    source_logger = result_logger(f"transfer_{args.source}", datetime_str, vars(args))
    source_evaluator, _ = load_evaluator(args.source, system, source_logger, args.model_name)

    num_iters = 1 if args.debug else args.num_iterations
    batch_size = 1 if args.debug else args.batch_size

    if args.mode == 'SATASystem':
        lr = 0.01
        await source_evaluator.optimize_system(
            num_iters=num_iters, lr=lr, batch_size=batch_size,
            alpha1=0.01, alpha2=0.005,
        )
    else:
        lr = 0.1
        edge_probs = await source_evaluator.optimize_system(
            num_iters=num_iters, lr=lr, batch_size=batch_size,
        )

    # Evaluate on source (in-domain)
    limit = 2 if args.debug else None
    print(f"\n--- Evaluating on source: {args.source} ---")
    if args.mode == 'SATASystem':
        source_score = await source_evaluator.evaluate_system(
            mode='sata_system', limit_questions=limit, batch_size=batch_size)
    else:
        source_score = await source_evaluator.evaluate_system(
            mode='external_edge_probs', edge_probs=edge_probs,
            limit_questions=limit, batch_size=batch_size)
    print(f"Source ({args.source}) accuracy: {source_score:.4f}\n")

    # Phase 2: Zero-shot transfer to target tasks
    results = {args.source: source_score}
    for target in target_tasks:
        if target == args.source:
            continue
        if target not in TASK_CONFIG:
            print(f"Unknown target task: {target}, skipping.")
            continue
        if TASK_CONFIG[target]['agents'] != agent_list:
            print(f"Agent mismatch for {target}, skipping.")
            continue

        print(f"\n--- Phase 2: Zero-shot transfer to {target} ---")
        target_logger = result_logger(f"transfer_{target}", datetime_str, vars(args))
        target_evaluator, _ = load_evaluator(target, system, target_logger, args.model_name)

        if args.mode == 'SATASystem':
            target_score = await target_evaluator.evaluate_system(
                mode='sata_system', limit_questions=limit, batch_size=batch_size)
        else:
            target_score = await target_evaluator.evaluate_system(
                mode='external_edge_probs', edge_probs=edge_probs,
                limit_questions=limit, batch_size=batch_size)

        results[target] = target_score
        print(f"Target ({target}) accuracy: {target_score:.4f}")

    # Summary
    print("\n" + "=" * 50)
    print("Cross-Task Transfer Results:")
    print("=" * 50)
    print(f"{'Task':<20}{'Accuracy':>10}")
    print("-" * 30)
    for task, score in results.items():
        label = f"{task} (source)" if task == args.source else f"{task} (transfer)"
        print(f"{label:<20}{score:>10.4f}")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())

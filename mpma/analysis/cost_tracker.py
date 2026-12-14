#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Token/cost tracking for MPAS experiments.

Wraps the global Cost/PromptTokens/CompletionTokens singletons to provide
per-phase (train batch / eval batch) and per-experiment accounting.
"""

import os
import json
from typing import Dict, List, Optional, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mpma.utils.globals import Cost, PromptTokens, CompletionTokens
from mpma.utils.const import MPMA_ROOT


class CostTracker:
    """Track and visualize API costs per training/evaluation phase."""

    def __init__(self, experiment_name: str, record_time: str):
        self.experiment_name = experiment_name
        self.record_time = record_time

        self._train_records: List[Dict[str, Any]] = []
        self._eval_records: List[Dict[str, Any]] = []
        self._cumulative_cost = 0.0
        self._cumulative_prompt = 0
        self._cumulative_completion = 0

        self._output_dir = os.path.join(MPMA_ROOT, "analysis", experiment_name, record_time)
        os.makedirs(self._output_dir, exist_ok=True)

    def _read_and_reset(self) -> Dict[str, float]:
        """Read current global counters and reset them for next phase."""
        cost = Cost.instance().value
        prompt = int(PromptTokens.instance().value)
        completion = int(CompletionTokens.instance().value)

        delta_cost = cost - self._cumulative_cost
        delta_prompt = prompt - self._cumulative_prompt
        delta_completion = completion - self._cumulative_completion

        self._cumulative_cost = cost
        self._cumulative_prompt = prompt
        self._cumulative_completion = completion

        return {
            "cost": delta_cost,
            "prompt_tokens": delta_prompt,
            "completion_tokens": delta_completion,
            "total_tokens": delta_prompt + delta_completion,
            "cumulative_cost": cost,
            "cumulative_prompt_tokens": prompt,
            "cumulative_completion_tokens": completion,
        }

    def record_train_batch(self, iteration: int, accuracy: float):
        """Call after each training batch to record token usage."""
        delta = self._read_and_reset()
        delta["iteration"] = iteration
        delta["accuracy"] = accuracy
        self._train_records.append(delta)

    def record_eval_batch(self, batch_idx: int):
        """Call after each eval batch."""
        delta = self._read_and_reset()
        delta["batch_idx"] = batch_idx
        self._eval_records.append(delta)

    def get_total_cost(self) -> float:
        return Cost.instance().value

    def get_total_tokens(self) -> int:
        return int(PromptTokens.instance().value + CompletionTokens.instance().value)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_cost_over_training(self):
        """Cumulative cost and per-batch token usage over training."""
        if not self._train_records:
            print("[CostTracker] No training records.")
            return

        iters = [r["iteration"] for r in self._train_records]
        cum_costs = [r["cumulative_cost"] for r in self._train_records]
        batch_tokens = [r["total_tokens"] for r in self._train_records]
        accuracies = [r["accuracy"] for r in self._train_records]

        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

        axes[0].plot(iters, cum_costs, color='#d62728', linewidth=2, marker='o', markersize=3)
        axes[0].set_ylabel("Cumulative Cost ($)", fontsize=11)
        axes[0].set_title("API Cost & Token Usage During Training", fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3)

        axes[1].bar(iters, batch_tokens, color='#4C72B0', alpha=0.7, edgecolor='white')
        axes[1].set_ylabel("Tokens per Batch", fontsize=11)
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(iters, accuracies, color='#2ca02c', linewidth=2, marker='o', markersize=3)
        axes[2].set_ylabel("Accuracy", fontsize=11)
        axes[2].set_xlabel("Training Iteration", fontsize=11)
        axes[2].set_ylim(-0.05, 1.15)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self._output_dir, "cost_training.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[CostTracker] Training cost chart saved to {path}")
        return path

    def plot_cost_accuracy_tradeoff(self, other_results: Optional[List[Dict]] = None):
        """
        Cost vs Accuracy scatter plot.

        Args:
            other_results: list of {"label": str, "cost": float, "accuracy": float}
                for comparing different topologies.
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        if other_results:
            for r in other_results:
                ax.scatter(r["cost"], r["accuracy"], s=120, label=r["label"],
                           zorder=5, edgecolors='black', linewidth=0.8)

        if self._train_records:
            total_train_cost = sum(r["cost"] for r in self._train_records)
            total_eval_cost = sum(r["cost"] for r in self._eval_records)
            ax.annotate(
                f"Train cost: ${total_train_cost:.4f}\nEval cost: ${total_eval_cost:.4f}",
                xy=(0.02, 0.02), xycoords='axes fraction', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8),
            )

        ax.set_xlabel("API Cost ($)", fontsize=12)
        ax.set_ylabel("Accuracy", fontsize=12)
        ax.set_title("Cost-Accuracy Trade-off", fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        path = os.path.join(self._output_dir, "cost_accuracy_tradeoff.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[CostTracker] Cost-accuracy chart saved to {path}")
        return path

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def save_records(self):
        """Dump all records to JSON for further processing."""
        data = {
            "experiment": self.experiment_name,
            "record_time": self.record_time,
            "total_cost": self.get_total_cost(),
            "total_tokens": self.get_total_tokens(),
            "train_records": self._train_records,
            "eval_records": self._eval_records,
        }
        path = os.path.join(self._output_dir, "cost_records.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[CostTracker] Cost records saved to {path}")
        return path

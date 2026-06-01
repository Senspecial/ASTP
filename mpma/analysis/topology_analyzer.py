#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Topology analysis and visualization toolkit for MPAS.

Generates publication-ready figures:
  - Edge probability heatmaps (Agent × Agent)
  - Role centrality bar charts (in-degree / out-degree)
  - Training topology evolution (edge probability curves over iterations)
  - Correct-vs-incorrect topology comparison
  - SATA routing diagnostics
"""

import os
import json
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from mpma.utils.const import MPMA_ROOT


class TopologyAnalyzer:
    """Collects topology snapshots during training and generates analysis plots."""

    def __init__(self, system, experiment_name: str, record_time: str):
        self.system = system
        self.experiment_name = experiment_name
        self.record_time = record_time

        self._agent_roles: Dict[str, str] = {}
        for aid, agent in system.agents.items():
            self._agent_roles[aid] = agent.agent_name
        self._agent_roles[system.decision_agent.id] = "FinalDecision"

        self._role_order = list(self._agent_roles.values())
        self._id_order = list(self._agent_roles.keys())

        self._history: List[Dict[str, Any]] = []
        self._eval_records: List[Dict[str, Any]] = []

        self._output_dir = os.path.join(MPMA_ROOT, "analysis", experiment_name, record_time)
        os.makedirs(self._output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Recording helpers (called during train / eval loops)
    # ------------------------------------------------------------------

    def record_training_snapshot(
        self,
        iteration: int,
        edge_probs,  # torch.Tensor
        accuracy: float,
        loss: float,
        edgelist: Optional[Dict[str, List[str]]] = None,
    ):
        """Call once per training batch to record topology evolution."""
        import torch
        probs_np = edge_probs.detach().cpu().numpy().tolist()
        connections = self.system.connection_dist.potential_connections
        snapshot = {
            "iteration": iteration,
            "accuracy": accuracy,
            "loss": loss,
            "edge_probs": {
                f"{self._agent_roles.get(s, s)}->{self._agent_roles.get(d, d)}": p
                for (s, d), p in zip(connections, probs_np)
            },
        }
        if edgelist is not None:
            active_edges = []
            for src, dsts in edgelist.items():
                for dst in dsts:
                    active_edges.append(
                        f"{self._agent_roles.get(src, src)}->{self._agent_roles.get(dst, dst)}"
                    )
            snapshot["active_edges"] = active_edges
        self._history.append(snapshot)

    def record_eval_sample(
        self,
        question: str,
        predicted: str,
        correct: str,
        is_correct: bool,
        edgelist: Optional[Dict[str, List[str]]],
    ):
        """Call once per eval sample to analyse correct-vs-incorrect topologies."""
        active = []
        if edgelist is not None:
            for src, dsts in edgelist.items():
                for dst in dsts:
                    active.append((
                        self._agent_roles.get(src, src),
                        self._agent_roles.get(dst, dst),
                    ))
        self._eval_records.append({
            "question": question[:120],
            "predicted": predicted,
            "correct": correct,
            "is_correct": is_correct,
            "edges": active,
        })

    # ------------------------------------------------------------------
    # Plotting: Edge Probability Heatmap
    # ------------------------------------------------------------------

    def plot_edge_heatmap(self, edge_probs=None, title_suffix: str = ""):
        """Agent × Agent edge probability heatmap."""
        import torch

        if edge_probs is None:
            from mpma.optimizer.edge_optimizer.parameterization import SATADistribution
            if isinstance(self.system.connection_dist, SATADistribution):
                with torch.no_grad():
                    _, gating = self.system.connection_dist._compute_edge_scores(
                        self.system.connection_dist.default_query_embed
                    )
                    edge_probs = torch.sigmoid(gating)
            else:
                edge_probs = torch.sigmoid(self.system.connection_dist.edge_logits)

        probs_np = edge_probs.detach().cpu().numpy()
        connections = self.system.connection_dist.potential_connections

        roles = [r for r in self._role_order if r != "FinalDecision"]
        all_roles = roles + ["FinalDecision"]
        n = len(all_roles)
        matrix = np.full((n, n), np.nan)

        role_idx = {r: i for i, r in enumerate(all_roles)}
        for (src_id, dst_id), prob in zip(connections, probs_np):
            src_role = self._agent_roles.get(src_id, src_id)
            dst_role = self._agent_roles.get(dst_id, dst_id)
            if src_role in role_idx and dst_role in role_idx:
                matrix[role_idx[src_role], role_idx[dst_role]] = prob

        fig, ax = plt.subplots(figsize=(8, 6.5))
        mask = np.isnan(matrix)
        sns.heatmap(
            matrix, mask=mask, annot=True, fmt=".2f",
            xticklabels=all_roles, yticklabels=all_roles,
            cmap="YlOrRd", vmin=0, vmax=1,
            linewidths=0.5, linecolor='white',
            cbar_kws={"label": "Edge Probability"},
            ax=ax,
        )
        ax.set_xlabel("Destination Agent", fontsize=12)
        ax.set_ylabel("Source Agent", fontsize=12)
        title = f"Edge Probability Heatmap"
        if title_suffix:
            title += f" ({title_suffix})"
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.xticks(rotation=30, ha='right', fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()

        path = os.path.join(self._output_dir, "edge_heatmap.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[Analysis] Edge heatmap saved to {path}")
        return path

    # ------------------------------------------------------------------
    # Plotting: Role Centrality
    # ------------------------------------------------------------------

    def plot_centrality(self, edgelist: Optional[Dict[str, List[str]]] = None):
        """Bar chart of in-degree and out-degree per agent role."""
        if edgelist is None:
            edgelist = self.system.edgelist
        if edgelist is None:
            print("[Analysis] No edgelist available for centrality plot.")
            return

        in_deg = defaultdict(int)
        out_deg = defaultdict(int)
        for src, dsts in edgelist.items():
            src_role = self._agent_roles.get(src, src)
            out_deg[src_role] += len(dsts)
            for dst in dsts:
                dst_role = self._agent_roles.get(dst, dst)
                in_deg[dst_role] += 1

        roles = [r for r in self._role_order if r in in_deg or r in out_deg]
        in_vals = [in_deg.get(r, 0) for r in roles]
        out_vals = [out_deg.get(r, 0) for r in roles]

        x = np.arange(len(roles))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9, 5))
        bars_in = ax.bar(x - width / 2, in_vals, width, label='In-Degree', color='#4C72B0', edgecolor='white')
        bars_out = ax.bar(x + width / 2, out_vals, width, label='Out-Degree', color='#DD8452', edgecolor='white')

        ax.set_xlabel('Agent Role', fontsize=12)
        ax.set_ylabel('Degree', fontsize=12)
        ax.set_title('Agent Communication Centrality', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(roles, rotation=20, ha='right', fontsize=9)
        ax.legend(fontsize=10)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        for bar in bars_in:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f'{int(h)}', xy=(bar.get_x() + bar.get_width() / 2, h),
                            ha='center', va='bottom', fontsize=9)
        for bar in bars_out:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f'{int(h)}', xy=(bar.get_x() + bar.get_width() / 2, h),
                            ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        path = os.path.join(self._output_dir, "centrality.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[Analysis] Centrality chart saved to {path}")
        return path

    # ------------------------------------------------------------------
    # Plotting: Training Topology Evolution
    # ------------------------------------------------------------------

    def plot_topology_evolution(self):
        """Edge probability curves over training iterations."""
        if not self._history:
            print("[Analysis] No training history recorded.")
            return

        edge_names = list(self._history[0]["edge_probs"].keys())
        iterations = [s["iteration"] for s in self._history]
        accuracies = [s["accuracy"] for s in self._history]
        losses = [s["loss"] for s in self._history]

        fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1, 1]})

        palette = sns.color_palette("husl", len(edge_names))
        for i, edge_name in enumerate(edge_names):
            probs = [s["edge_probs"][edge_name] for s in self._history]
            axes[0].plot(iterations, probs, label=edge_name, color=palette[i],
                         linewidth=1.5, alpha=0.85)

        axes[0].set_ylabel("Edge Probability", fontsize=12)
        axes[0].set_title("Topology Evolution During Training", fontsize=14, fontweight='bold')
        axes[0].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, ncol=1)
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.4)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(iterations, accuracies, color='#2ca02c', linewidth=1.8, marker='o', markersize=3)
        axes[1].set_ylabel("Accuracy", fontsize=12)
        axes[1].set_ylim(-0.05, 1.15)
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(iterations, losses, color='#d62728', linewidth=1.8, marker='o', markersize=3)
        axes[2].set_ylabel("Loss", fontsize=12)
        axes[2].set_xlabel("Training Iteration", fontsize=12)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self._output_dir, "topology_evolution.png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"[Analysis] Topology evolution saved to {path}")
        return path

    # ------------------------------------------------------------------
    # Plotting: Correct vs Incorrect Topology Comparison
    # ------------------------------------------------------------------

    def plot_correct_vs_incorrect(self):
        """Compare average edge activation rates for correct vs incorrect samples."""
        if not self._eval_records:
            print("[Analysis] No eval records to compare.")
            return

        correct_counts = defaultdict(int)
        incorrect_counts = defaultdict(int)
        n_correct = 0
        n_incorrect = 0

        for rec in self._eval_records:
            edge_set = rec["edges"]
            if rec["is_correct"]:
                n_correct += 1
                for e in edge_set:
                    correct_counts[f"{e[0]}->{e[1]}"] += 1
            else:
                n_incorrect += 1
                for e in edge_set:
                    incorrect_counts[f"{e[0]}->{e[1]}"] += 1

        if n_correct == 0 or n_incorrect == 0:
            print("[Analysis] Need both correct and incorrect samples for comparison.")
            return

        all_edges = sorted(set(list(correct_counts.keys()) + list(incorrect_counts.keys())))
        correct_rates = [correct_counts.get(e, 0) / n_correct for e in all_edges]
        incorrect_rates = [incorrect_counts.get(e, 0) / n_incorrect for e in all_edges]

        x = np.arange(len(all_edges))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - width / 2, correct_rates, width, label=f'Correct (n={n_correct})',
               color='#2ca02c', alpha=0.8, edgecolor='white')
        ax.bar(x + width / 2, incorrect_rates, width, label=f'Incorrect (n={n_incorrect})',
               color='#d62728', alpha=0.8, edgecolor='white')

        ax.set_xlabel('Communication Edge', fontsize=12)
        ax.set_ylabel('Activation Rate', fontsize=12)
        ax.set_title('Topology Pattern: Correct vs Incorrect Predictions', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(all_edges, rotation=45, ha='right', fontsize=7)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self._output_dir, "correct_vs_incorrect.png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"[Analysis] Correct vs incorrect comparison saved to {path}")
        return path

    # ------------------------------------------------------------------
    # SATA Routing Diagnostics
    # ------------------------------------------------------------------

    def plot_sata_routing(self, query_text: Optional[str] = None):
        """SATA-specific: edge score decomposition and pool analysis."""
        from mpma.optimizer.edge_optimizer.parameterization import SATADistribution
        import torch

        if not isinstance(self.system.connection_dist, SATADistribution):
            print("[Analysis] SATA routing plot requires SATADistribution.")
            return

        dist = self.system.connection_dist
        info = dist.get_routing_info(query_text)

        edges = [f"{r['src_role'][:8]}->{r['dst_role'][:8]}" for r in info]
        routing_scores = [r['routing_score'] for r in info]
        gating_scores = [r['gating_score'] for r in info]
        probs = [r['prob'] for r in info]
        in_pool = [r['in_pool'] for r in info]

        colors = ['#2ca02c' if ip else '#4C72B0' for ip in in_pool]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

        ax1.barh(range(len(edges)), routing_scores, color=colors, edgecolor='white', alpha=0.85)
        ax1.set_yticks(range(len(edges)))
        ax1.set_yticklabels(edges, fontsize=7)
        ax1.set_xlabel('Routing Score (with bias)', fontsize=11)
        ax1.set_title('SATA Routing Scores (green = same expert pool)', fontsize=13, fontweight='bold')
        ax1.invert_yaxis()
        ax1.grid(True, axis='x', alpha=0.3)

        ax2.barh(range(len(edges)), probs, color=colors, edgecolor='white', alpha=0.85)
        ax2.set_yticks(range(len(edges)))
        ax2.set_yticklabels(edges, fontsize=7)
        ax2.set_xlabel('Edge Probability (sigmoid)', fontsize=11)
        ax2.set_title('SATA Edge Probabilities', fontsize=13, fontweight='bold')
        ax2.invert_yaxis()
        ax2.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='threshold=0.5')
        ax2.legend(fontsize=9)
        ax2.grid(True, axis='x', alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self._output_dir, "sata_routing.png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"[Analysis] SATA routing diagnostics saved to {path}")
        return path

    # ------------------------------------------------------------------
    # Emergent Pool Discovery (Agent Embedding Clustering)
    # ------------------------------------------------------------------

    def plot_embedding_space(self):
        """2D t-SNE / PCA projection of agent embeddings with discovered clusters."""
        from mpma.optimizer.edge_optimizer.parameterization import SATADistribution
        import torch

        if not isinstance(self.system.connection_dist, SATADistribution):
            print("[Analysis] Embedding space plot requires SATADistribution.")
            return

        dist = self.system.connection_dist
        comparison = dist.compare_pools()

        roles = comparison['roles']
        sim_matrix = comparison['similarity_matrix']
        discovered = comparison['discovered']
        hardcoded = comparison['hardcoded']
        agreement = comparison['agreement']

        disc_map = {}
        for pool_name, pool_roles in discovered.items():
            for r in pool_roles:
                disc_map[r] = pool_name

        hard_map = {}
        for pool_name, pool_roles in hardcoded.items():
            for r in pool_roles:
                hard_map[r] = pool_name

        with torch.no_grad():
            embeds = dist.agent_embeddings.detach().cpu().numpy()
        non_dec_ids = [aid for aid in dist.agent_ids if aid != dist.decision_operation_id]
        non_dec_idx = [dist.agent_id_to_idx[aid] for aid in non_dec_ids]
        X = embeds[non_dec_idx]

        if X.shape[1] > 2 and X.shape[0] >= 3:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            X_2d = pca.fit_transform(X)
            method_label = f"PCA (var={pca.explained_variance_ratio_.sum():.1%})"
        elif X.shape[1] == 2:
            X_2d = X
            method_label = "Raw 2D"
        else:
            X_2d = X[:, :2] if X.shape[1] >= 2 else np.column_stack([X[:, 0], np.zeros(len(X))])
            method_label = "First 2 dims"

        disc_pools = sorted(set(disc_map.values()))
        pool_colors = sns.color_palette("husl", len(disc_pools))
        pool_color_map = {p: pool_colors[i] for i, p in enumerate(disc_pools)}

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # --- Panel 1: Discovered clusters ---
        ax = axes[0]
        for i, role in enumerate(roles):
            pool = disc_map.get(role, 'unknown')
            color = pool_color_map.get(pool, 'gray')
            ax.scatter(X_2d[i, 0], X_2d[i, 1], c=[color], s=200, edgecolors='black',
                       linewidth=1.2, zorder=5)
            ax.annotate(role, (X_2d[i, 0], X_2d[i, 1]),
                        textcoords="offset points", xytext=(8, 8), fontsize=9, fontweight='bold')

        for pool_name in disc_pools:
            pool_idx = [i for i, r in enumerate(roles) if disc_map.get(r) == pool_name]
            if len(pool_idx) > 1:
                from matplotlib.patches import Ellipse
                pts = X_2d[pool_idx]
                cx, cy = pts.mean(axis=0)
                sx = max(pts[:, 0].std() * 2.5, 0.1)
                sy = max(pts[:, 1].std() * 2.5, 0.1)
                ell = Ellipse((cx, cy), sx * 2, sy * 2, alpha=0.15,
                              color=pool_color_map[pool_name])
                ax.add_patch(ell)

        ax.set_title("Discovered Pools (from embeddings)", fontsize=12, fontweight='bold')
        ax.set_xlabel(method_label, fontsize=10)
        ax.grid(True, alpha=0.3)

        # --- Panel 2: Hardcoded pools for comparison ---
        ax = axes[1]
        hard_pools = sorted(set(hard_map.values()))
        hard_pool_colors = sns.color_palette("Set2", len(hard_pools))
        hard_color_map = {p: hard_pool_colors[i] for i, p in enumerate(hard_pools)}

        for i, role in enumerate(roles):
            pool = hard_map.get(role, 'unknown')
            color = hard_color_map.get(pool, 'gray')
            ax.scatter(X_2d[i, 0], X_2d[i, 1], c=[color], s=200, edgecolors='black',
                       linewidth=1.2, zorder=5)
            ax.annotate(role, (X_2d[i, 0], X_2d[i, 1]),
                        textcoords="offset points", xytext=(8, 8), fontsize=9, fontweight='bold')

        ax.set_title(f"Hardcoded Pools (DEFAULT_POOLS)", fontsize=12, fontweight='bold')
        ax.set_xlabel(method_label, fontsize=10)
        ax.grid(True, alpha=0.3)

        # --- Panel 3: Cosine similarity heatmap ---
        ax = axes[2]
        mask = np.eye(len(roles), dtype=bool)
        sns.heatmap(sim_matrix, mask=mask, annot=True, fmt=".2f",
                    xticklabels=roles, yticklabels=roles,
                    cmap="RdYlGn", vmin=-1, vmax=1,
                    linewidths=0.5, linecolor='white', ax=ax,
                    cbar_kws={"label": "Cosine Similarity"})
        ax.set_title(f"Agent Embedding Similarity\n(agreement={agreement:.0%})",
                     fontsize=12, fontweight='bold')
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)

        plt.tight_layout()
        path = os.path.join(self._output_dir, "embedding_space.png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"[Analysis] Embedding space & pool discovery saved to {path}")

        pool_info = {
            "discovered_pools": discovered,
            "hardcoded_pools": hardcoded,
            "agreement": agreement,
            "roles": roles,
        }
        pool_path = os.path.join(self._output_dir, "pool_discovery.json")
        with open(pool_path, 'w') as f:
            json.dump(pool_info, f, indent=2, ensure_ascii=False)
        print(f"[Analysis] Pool discovery data saved to {pool_path}")

        return path

    # ------------------------------------------------------------------
    # Summary report
    # ------------------------------------------------------------------

    def generate_report(self, edge_probs=None):
        """Generate all available plots and save a JSON summary."""
        paths = []

        paths.append(self.plot_edge_heatmap(edge_probs))
        if self.system.edgelist:
            paths.append(self.plot_centrality())

        if self._history:
            paths.append(self.plot_topology_evolution())

        if self._eval_records:
            paths.append(self.plot_correct_vs_incorrect())

        from mpma.optimizer.edge_optimizer.parameterization import SATADistribution
        if isinstance(self.system.connection_dist, SATADistribution):
            paths.append(self.plot_sata_routing())
            paths.append(self.plot_embedding_space())

        summary = {
            "experiment": self.experiment_name,
            "record_time": self.record_time,
            "num_agents": len(self.system.agents),
            "agent_roles": self._role_order,
            "training_snapshots": len(self._history),
            "eval_samples": len(self._eval_records),
            "eval_correct": sum(1 for r in self._eval_records if r["is_correct"]),
            "eval_incorrect": sum(1 for r in self._eval_records if not r["is_correct"]),
            "output_files": [p for p in paths if p],
        }

        summary_path = os.path.join(self._output_dir, "analysis_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[Analysis] Summary saved to {summary_path}")

        history_path = os.path.join(self._output_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(self._history, f, indent=2, ensure_ascii=False)
        print(f"[Analysis] Training history saved to {history_path}")

        return summary

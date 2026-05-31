#!/usr/bin/env python3
"""
Sparsity figure for SAMAS Section 5.4.

Produces a single half-column, two-panel figure (Figure_sparsity.png), one panel
per task, each showing the sparsity-accuracy trade-off across topologies. SAMAS
should sit top-left (few active edges, high accuracy).

Load balance is reported separately as a LaTeX table (in-degree Gini), not here.

Replace DEMO with real numbers:
  * sparsity ratio = |active edges| / |candidate edges|
  * accuracy       = task accuracy of that topology
Pass --data <json> with the same schema to override.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Per task: method -> (sparsity_ratio, accuracy). Accuracies match Table 1.
# ----------------------------------------------------------------------
DEMO = {
    "GSM8K": {
        "Complete":   (1.00, 94.0),
        "Random":     (0.50, 90.4),
        "MPAS":       (0.45, 95.9),
        "G-Designer": (0.40, 93.9),
        "SAMAS":      (0.20, 96.7),
    },
    "HumanEval": {
        "Complete":   (1.00, 83.1),
        "Random":     (0.50, 82.4),
        "MPAS":       (0.45, 87.2),
        "G-Designer": (0.40, 83.9),
        "SAMAS":      (0.20, 89.1),
    },
}

STYLE = {
    "Complete":   {"color": "#8C8C8C", "marker": "s"},
    "Random":     {"color": "#B07AA1", "marker": "^"},
    "MPAS":       {"color": "#4C72B0", "marker": "D"},
    "G-Designer": {"color": "#59A14F", "marker": "P"},
    "SAMAS":      {"color": "#D1495B", "marker": "o"},
}


def plot(data: dict, output: str) -> None:
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6,
            "figure.dpi": 150,
        }
    )

    tasks = list(data.keys())
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.45, 1.75),
                             constrained_layout=True)
    if len(tasks) == 1:
        axes = [axes]

    for ax, task in zip(axes, tasks):
        for method, (sp, acc) in data[task].items():
            st = STYLE.get(method, {})
            ax.scatter(sp, acc, s=40, color=st.get("color"),
                       marker=st.get("marker", "o"), edgecolor="white",
                       linewidth=0.6, zorder=3, label=method)
        ax.set_title(task, fontsize=8, pad=3)
        ax.set_xlabel("Sparsity ratio")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(x=0.20)
        # Snap y-limits to tick multiples so the top tick == top edge and the
        # bottom tick == bottom edge: keeps per-panel ranges but aligns the
        # frame edges across panels.
        accs = [acc for (_sp, acc) in data[task].values()]
        step = 2.0
        lo = np.floor(min(accs) / step) * step
        hi = np.ceil(max(accs) / step) * step
        ax.set_yticks(np.arange(lo, hi + 0.01, step))
        # Pad by the same fraction of the range on both panels: ticks stay at the
        # same relative height (edges aligned) but no longer touch the frame.
        pad = (hi - lo) * 0.14
        ax.set_ylim(lo - pad, hi + pad)
        # Each panel carries its own compact legend in the empty top-right.
        ax.legend(frameon=False, fontsize=6, loc="upper right",
                  handlelength=0.9, handletextpad=0.3, labelspacing=0.25,
                  borderaxespad=0.2, markerscale=0.8, scatterpoints=1)

    axes[0].set_ylabel("Accuracy (%)")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")


# ----------------------------------------------------------------------
# Load balance: per-agent weighted in-degree d_i for each method/task.
# Lists are per-receiver in-degree; balance = how flat the distribution is.
# ----------------------------------------------------------------------
DEMO_BALANCE = {
    "GSM8K": {
        "Complete":   [4.0, 4.0, 3.9, 4.0, 4.1],
        "Random":     [1.8, 1.6, 1.0, 0.9, 0.8],
        "MPAS":       [1.0, 1.2, 1.6, 2.0, 1.1],
        "G-Designer": [1.6, 1.4, 1.2, 1.1, 1.0],
        "SAMAS":      [1.6, 1.4, 1.5, 1.3, 1.5],
    },
    "HumanEval": {
        "Complete":   [5.0, 5.0, 4.9, 5.0, 5.1, 5.0],
        "Random":     [2.0, 1.7, 1.1, 1.0, 0.9, 0.8],
        "MPAS":       [1.0, 1.3, 1.7, 2.0, 1.1, 1.2],
        "G-Designer": [1.7, 1.5, 1.4, 1.2, 1.1, 1.0],
        "SAMAS":      [1.7, 1.5, 1.6, 1.4, 1.5, 1.6],
    },
}


def plot_balance(data: dict, output: str) -> None:
    """Per-method in-degree share distribution (box + jittered points)."""
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "figure.dpi": 150,
        }
    )

    tasks = list(data.keys())
    methods = ["Complete", "Random", "MPAS", "G-Designer", "SAMAS"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.45, 1.85),
                             constrained_layout=True, sharey=False)
    if len(tasks) == 1:
        axes = [axes]

    # Common y-range so the two panels line up (same ylim => same ticks),
    # while each panel keeps its own tick labels.
    all_shares = [
        np.asarray(data[t][m], dtype=float) / np.asarray(data[t][m], dtype=float).sum()
        for t in tasks for m in methods
    ]
    gmin = min(s.min() for s in all_shares)
    gmax = max(s.max() for s in all_shares)
    pad = 0.02
    ylo, yhi = gmin - pad, gmax + pad

    rng = np.random.default_rng(0)
    for ax, task in zip(axes, tasks):
        # Normalize to in-degree share so methods are comparable; flat = balanced.
        shares = []
        n_max = 0
        for m in methods:
            arr = np.asarray(data[task][m], dtype=float)
            shares.append(arr / arr.sum())
            n_max = max(n_max, len(arr))
        positions = range(1, len(methods) + 1)
        bp = ax.boxplot(shares, positions=list(positions), widths=0.55,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=1.0),
                        whiskerprops=dict(color="#888888", linewidth=0.8),
                        capprops=dict(color="#888888", linewidth=0.8))
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(STYLE[m]["color"])
            patch.set_alpha(0.45)
            patch.set_edgecolor(STYLE[m]["color"])
        for pos, m, s in zip(positions, methods, shares):
            jit = (rng.random(len(s)) - 0.5) * 0.18
            ax.scatter(pos + jit, s, s=8, color=STYLE[m]["color"],
                       edgecolor="white", linewidth=0.4, zorder=3)
        # Uniform reference (perfectly balanced share = 1/n).
        ax.axhline(1.0 / n_max, ls=":", color="#555555", linewidth=0.8)
        ax.set_ylim(ylo, yhi)
        ax.set_title(task, fontsize=8, pad=3)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(methods, rotation=25, ha="right")
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("In-degree share")
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SAMAS sparsity & load-balance figures (per task).")
    parser.add_argument("--data", default=None,
                        help="Optional JSON: {task: {method: [sparsity, accuracy]}}.")
    parser.add_argument("--balance_data", default=None,
                        help="Optional JSON: {task: {method: [in-degree per agent]}}.")
    parser.add_argument("--out", default="paper/figures/Figure4.png")
    parser.add_argument("--out_balance", default="paper/figures/Figure5.png")
    args = parser.parse_args()

    data = DEMO
    if args.data:
        with open(args.data, encoding="utf-8") as f:
            data = json.load(f)
    plot(data, args.out)

    balance = DEMO_BALANCE
    if args.balance_data:
        with open(args.balance_data, encoding="utf-8") as f:
            balance = json.load(f)
    plot_balance(balance, args.out_balance)


if __name__ == "__main__":
    main()

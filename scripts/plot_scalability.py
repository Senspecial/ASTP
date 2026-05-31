#!/usr/bin/env python3
"""
Scalability figures for SAMAS Section 5.5.

Produces two half-column, two-panel line charts (MMLU + AQuA):
  * Figure_scal_agents.png : x = number of agents,        y = time per round (s)
  * Figure_scal_rounds.png : x = communication rounds T,  y = time per round (s)

Each panel plots one line per method. Replace the DEMO_* dictionaries with
numbers parsed from logs (eval-batch wall time / (samples x rounds)).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Data. Replace with real measurements (or pass --data <json>).
# Units: average running time per communication round (seconds).
# ----------------------------------------------------------------------
DEMO = {
    "agents": {
        "x": [3, 5, 7, 9, 11],
        "xlabel": "Number of agents",
        "SVAMP": {
            "MPAS": [2.2, 4.0, 6.5, 9.5, 13.5],
            "ARG-Designer": [2.0, 3.0, 4.2, 5.5, 7.0],
            "SAMAS": [1.9, 2.4, 2.9, 3.4, 3.9],
        },
        "MultiArith": {
            "MPAS": [2.0, 3.6, 5.8, 8.6, 12.0],
            "ARG-Designer": [1.8, 2.7, 3.8, 5.0, 6.3],
            "SAMAS": [1.7, 2.2, 2.6, 3.0, 3.4],
        },
    },
    "rounds": {
        "x": [1, 2, 3, 4],
        "xlabel": "Communication rounds $T$",
        "SVAMP": {
            "MPAS": [3.2, 6.3, 9.6, 13.0],
            "ARG-Designer": [2.6, 5.0, 7.5, 10.1],
            "SAMAS": [2.1, 3.8, 5.4, 7.1],
        },
        "MultiArith": {
            "MPAS": [3.0, 5.9, 9.0, 12.2],
            "ARG-Designer": [2.4, 4.6, 7.0, 9.4],
            "SAMAS": [2.0, 3.6, 5.1, 6.7],
        },
    },
}

# Consistent styling per method across all panels.
STYLE = {
    "MPAS": {"color": "#4C72B0", "marker": "s", "ls": "--"},
    "ARG-Designer": {"color": "#8C8C8C", "marker": "^", "ls": "-."},
    "SAMAS": {"color": "#D1495B", "marker": "o", "ls": "-"},
}
TASKS = ["SVAMP", "MultiArith"]


def plot_experiment(block: dict, output: str) -> None:
    xlabel = block["xlabel"]
    x = block["x"]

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

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.7), constrained_layout=True)

    for ax, task in zip(axes, TASKS):
        series = block[task]
        for method, ys in series.items():
            st = STYLE.get(method, {})
            ax.plot(
                x, ys,
                label=method,
                color=st.get("color"),
                marker=st.get("marker", "o"),
                linestyle=st.get("ls", "-"),
                markersize=3.2,
                linewidth=1.3,
            )
        ax.set_title(task, fontsize=8, pad=3)
        ax.set_xlabel(xlabel)
        ax.set_xticks(x)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Time / round (s)")
    # Single shared legend on the left panel.
    axes[0].legend(frameon=False, handlelength=1.5, borderaxespad=0.2, loc="upper left")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SAMAS scalability line charts.")
    parser.add_argument("--data", default=None,
                        help="Optional JSON with the same schema as DEMO.")
    parser.add_argument("--out_agents", default="paper/figures/Figure_scal_agents.png")
    parser.add_argument("--out_rounds", default="paper/figures/Figure_scal_rounds.png")
    args = parser.parse_args()

    data = DEMO
    if args.data:
        with open(args.data, encoding="utf-8") as f:
            data = json.load(f)

    plot_experiment(data["agents"], args.out_agents)
    plot_experiment(data["rounds"], args.out_rounds)


if __name__ == "__main__":
    main()

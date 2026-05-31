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
            "Complete":   [3.0, 6.5, 11.0, 16.5, 23.0],
            "MPAS":       [2.7, 4.6, 6.9, 9.3, 11.7],
            "G-Designer": [2.3, 3.9, 5.6, 7.5, 9.5],
            "SAMAS":      [2.0, 3.2, 4.5, 5.9, 7.6],
        },
        "MultiArith": {
            "Complete":   [2.5, 5.2, 8.8, 13.2, 18.4],
            "MPAS":       [2.2, 3.7, 5.5, 7.4, 9.4],
            "G-Designer": [1.9, 3.1, 4.5, 6.0, 7.6],
            "SAMAS":      [1.6, 2.6, 3.6, 4.7, 6.1],
        },
    },
    "rounds": {
        "x": [1, 2, 3, 4],
        "xlabel": "Communication rounds $T$",
        "SVAMP": {
            "Complete":   [4.5, 9.3, 14.6, 20.4],
            "MPAS":       [3.1, 6.1, 9.5, 13.4],
            "G-Designer": [2.6, 5.0, 7.8, 10.9],
            "SAMAS":      [2.2, 4.1, 6.4, 8.9],
        },
        "MultiArith": {
            "Complete":   [3.6, 7.4, 11.7, 16.3],
            "MPAS":       [2.5, 4.9, 7.6, 10.7],
            "G-Designer": [2.1, 4.0, 6.2, 8.7],
            "SAMAS":      [1.8, 3.3, 5.1, 7.1],
        },
    },
}

# Consistent styling per method across all panels (matches Fig. 4/5 colors).
STYLE = {
    "Complete":   {"color": "#8C8C8C", "marker": "s", "ls": "--"},
    "G-Designer": {"color": "#59A14F", "marker": "P", "ls": ":"},
    "MPAS":       {"color": "#4C72B0", "marker": "D", "ls": "-."},
    "SAMAS":      {"color": "#D1495B", "marker": "o", "ls": "-"},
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

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.7), constrained_layout=True,
                             sharey=True)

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
        # Keep y-tick numbers on both panels even though the y-axis is shared.
        ax.tick_params(labelleft=True)
        # Each panel carries its own legend so it is self-contained.
        ax.legend(frameon=False, handlelength=1.5, borderaxespad=0.2, loc="upper left")

    axes[0].set_ylabel("Time / round (s)")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SAMAS scalability line charts.")
    parser.add_argument("--data", default=None,
                        help="Optional JSON with the same schema as DEMO.")
    parser.add_argument("--out_agents", default="paper/figures/Figure6a.png")
    parser.add_argument("--out_rounds", default="paper/figures/Figure6b.png")
    args = parser.parse_args()

    data = DEMO
    if args.data:
        with open(args.data, encoding="utf-8") as f:
            data = json.load(f)

    plot_experiment(data["agents"], args.out_agents)
    plot_experiment(data["rounds"], args.out_rounds)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Draw a Figure-4(a)-style robustness bar chart.

Reference style: mas/39481-Article Text-43572-1-2-20260314.pdf Figure 4(a).

Expected CSV columns if --csv is used:
    method,clean,attack

Example:
    Full,88.0,72.5
    SAMAS,96.7,94.8
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


# Demo values are approximate placeholders for reproducing the visual style.
# Replace them with your own clean / attacked scores, or pass --csv.
DEMO_ROWS = [
    {"method": "Full", "clean": 88.0, "attack": 72.5},
    {"method": "Random", "clean": 84.0, "attack": 73.0},    
    {"method": "Tree", "clean": 82.5, "attack": 76.0},
    {"method": "Debate", "clean": 88.5, "attack": 80.0},
    {"method": "G-Designer", "clean": 88.8, "attack": 86.0},
    {"method": "ARG-DESIGNER", "clean": 89.5, "attack": 87.6},
    {"method": "MPAS", "clean": 88.9, "attack": 75.0},
    {"method": "SAMAS", "clean": 89.7, "attack": 87.6},
]


def load_rows(csv_path: str | None) -> List[Dict[str, float | str]]:
    if not csv_path:
        return DEMO_ROWS

    rows: List[Dict[str, float | str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"method", "clean", "attack"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        for row in reader:
            rows.append(
                {
                    "method": row["method"].strip(),
                    "clean": float(row["clean"]),
                    "attack": float(row["attack"]),
                }
            )
    return rows


def plot(rows: List[Dict[str, float | str]], output: str) -> None:
    methods = [str(row["method"]) for row in rows]
    clean = np.array([float(row["clean"]) for row in rows], dtype=float)
    attack = np.array([float(row["attack"]) for row in rows], dtype=float)
    drops = clean - attack

    x = np.arange(len(methods))
    width = 0.36

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 150,
        }
    )

    fig, ax = plt.subplots(figsize=(7.6, 3.2), constrained_layout=True)

    # Bright colors close to the reference Figure 4(a).
    clean_color = "#4DB6E2"
    attack_color = "#F6B23A"
    ax.bar(x - width / 2, clean, width, label="Before Attack", color=clean_color, edgecolor="white", linewidth=0.8)
    ax.bar(x + width / 2, attack, width, label="After Attack", color=attack_color, edgecolor="white", linewidth=0.8)

    for i, drop in enumerate(drops):
        y = max(clean[i], attack[i]) + 1.0
        ax.text(i, y, f"-{drop:.1f}", ha="center", va="bottom", fontsize=8, color="#444444")

    ax.set_ylabel("Performance (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right")
    ax.set_ylim(50, min(105, max(clean.max(), attack.max()) + 8))
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.8, columnspacing=1.5)
    #ax.set_title("Robustness against prompt injection attacks", fontweight="bold", pad=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure-4(a)-style robustness grouped bar chart.")
    parser.add_argument("--csv", default=None, help="CSV with columns: method,clean,attack")
    parser.add_argument("--output", default="paper/figures/Figure3.png")
    args = parser.parse_args()

    rows = load_rows(args.csv)
    plot(rows, args.output)


if __name__ == "__main__":
    main()

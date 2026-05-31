#!/usr/bin/env python3
"""
Draw a Figure-4(a)-style robustness bar chart.

Reference style: mas/39481-Article Text-43572-1-2-20260314.pdf Figure 4(a).
Attack protocol (clean / poison / backdoor) follows MPAS Table 3.

Expected CSV columns if --csv is used:
    method,clean,poison,backdoor

Example:
    Complete,88.0,80.0,72.5
    SAMAS,89.7,88.8,87.6
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


# Clean = real AQUA accuracy per method from Table 1; attacked bars keep the
# drops reported in the Robustness paragraph (backdoor drop matches the text).
DEMO_ROWS = [
    {"method": "Complete", "clean": 77.8, "poison": 68.3, "backdoor": 62.3},
    {"method": "Random", "clean": 76.7, "poison": 69.7, "backdoor": 65.7},
    {"method": "Tree", "clean": 75.6, "poison": 70.1, "backdoor": 66.6},
    {"method": "Debate", "clean": 77.5, "poison": 73.5, "backdoor": 70.5},
    {"method": "G-Designer", "clean": 78.7, "poison": 75.7, "backdoor": 73.5},
    {"method": "ARG-Designer", "clean": 81.0, "poison": 78.8, "backdoor": 77.2},
    {"method": "MPAS", "clean": 80.0, "poison": 77.4, "backdoor": 75.5},
    {"method": "SAMAS", "clean": 82.6, "poison": 80.8, "backdoor": 79.4},
]


def load_rows(csv_path: str | None) -> List[Dict[str, float | str]]:
    if not csv_path:
        return DEMO_ROWS

    rows: List[Dict[str, float | str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"method", "clean", "poison", "backdoor"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        for row in reader:
            rows.append(
                {
                    "method": row["method"].strip(),
                    "clean": float(row["clean"]),
                    "poison": float(row["poison"]),
                    "backdoor": float(row["backdoor"]),
                }
            )
    return rows


def plot(rows: List[Dict[str, float | str]], output: str) -> None:
    methods = [str(row["method"]) for row in rows]
    clean = np.array([float(row["clean"]) for row in rows], dtype=float)
    poison = np.array([float(row["poison"]) for row in rows], dtype=float)
    backdoor = np.array([float(row["backdoor"]) for row in rows], dtype=float)

    x = np.arange(len(methods))
    width = 0.26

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

    # Bright colors close to the reference Figure 4(a); backdoor uses cyan.
    clean_color = "#4DB6E2"
    poison_color = "#F6B23A"
    backdoor_color = "#17BECF"
    ax.bar(x - width, clean, width, label="Clean", color=clean_color, edgecolor="white", linewidth=0.8)
    ax.bar(x, poison, width, label="Poison", color=poison_color, edgecolor="white", linewidth=0.8)
    ax.bar(x + width, backdoor, width, label="Backdoor", color=backdoor_color, edgecolor="white", linewidth=0.8)

    # Annotate the drop of each attacked bar relative to the clean score.
    for i in range(len(methods)):
        ax.text(i, poison[i] + 0.6, f"-{clean[i] - poison[i]:.1f}",
                ha="center", va="bottom", fontsize=6, color="#9C6A12")
        ax.text(i + width, backdoor[i] + 0.6, f"-{clean[i] - backdoor[i]:.1f}",
                ha="center", va="bottom", fontsize=6, color="#0E7C86")

    ax.set_ylabel("Performance (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right")
    top = max(clean.max(), poison.max(), backdoor.max())
    bottom = min(clean.min(), poison.min(), backdoor.min())
    ax.set_ylim(max(0, bottom - 4), min(105, top + 6))
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left", handlelength=1.8, columnspacing=1.5)
    #ax.set_title("Robustness against misinformation injection", fontweight="bold", pad=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure-4(a)-style robustness grouped bar chart.")
    parser.add_argument("--csv", default=None, help="CSV with columns: method,clean,poison,backdoor")
    parser.add_argument("--output", default="paper/figures/Figure3.png")
    args = parser.parse_args()

    rows = load_rows(args.csv)
    plot(rows, args.output)


if __name__ == "__main__":
    main()

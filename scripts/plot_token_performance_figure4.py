#!/usr/bin/env python3
"""
Draw a clean Figure-4-style token-performance bubble plot.

Expected CSV columns:
    dataset,method,tokens,score

Optional CSV column:
    category  # accepted for compatibility, but not displayed

Example:
    MMLU,Chain,1.2e5,83.00
    AQUA,SAMAS,6.5e6,97.00

If --csv is omitted, the script uses the demo data below.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator


DATASETS = ["MMLU", "AQUA", "GSM8K", "SVAMP"]

METHOD_CATEGORY = {
    "Vanilla": "Single-agent",
    "CoT": "Single-agent",
    "Chain": "Fixed MAS",
    "Tree": "Fixed MAS",
    "Complete Graph": "Fixed MAS",
    "Random Graph": "Fixed MAS",
    "LLM-Debate": "Debate MAS",
    "G-Designer": "Learnable MAS",
    "ARG-Designer": "Learnable MAS",
    "MPAS": "Learnable MAS",
    "SAMAS": "Ours",
}

# Method-specific styles. Category is intentionally not shown in the figure.
METHOD_STYLE = {
    "Chain": {"color": "#4C78A8"},
    "Tree": {"color": "#72B7B2"},
    "Complete Graph": {"color": "#B279A2"},
    "Random Graph": {"color": "#59A14F"},
    "LLM-Debate": {"color": "#F28E2B"},
    "G-Designer": {"color": "#8CD17D"},
    "ARG-Designer": {"color": "#499894"},
    "MPAS": {"color": "#9D7660"},
    "SAMAS": {"color": "#E15759"},
}

DISPLAY_NAME = {
    "Complete Graph": "Complete",
    "Random Graph": "Random",
}

LABEL_OFFSETS = {
    "SAMAS": (6, 8, "left"),
    "G-Designer": (6, -8, "left"),
    "ARG-Designer": (6, 8, "left"),
    "MPAS": (6, -8, "left"),
    "LLM-Debate": (-8, 6, "right"),
    "Complete Graph": (-8, -8, "right"),
    "Random Graph": (6, -8, "left"),
    "Chain": (6, 6, "left"),
    "Tree": (6, -8, "left"),
}

DATASET_LABEL_OFFSETS = {
    ("AQUA", "ARG-Designer"): (8, 8, "left"),
    ("AQUA", "G-Designer"): (8, -10, "left"),
    ("AQUA", "MPAS"): (8, -3, "left"),
    ("AQUA", "SAMAS"): (-8, 8, "right"),
    ("GSM8K", "ARG-Designer"): (8, 10, "left"),
    ("GSM8K", "G-Designer"): (8, -10, "left"),
    ("GSM8K", "MPAS"): (8, -2, "left"),
    ("GSM8K", "SAMAS"): (-8, 8, "right"),
    ("SVAMP", "ARG-Designer"): (8, 8, "left"),
    ("SVAMP", "G-Designer"): (8, -10, "left"),
    ("SVAMP", "SAMAS"): (-8, 8, "right"),
}

# Placeholder token values are for visualization only. Replace with real token logs
# or pass --csv path/to/results.csv.
DEMO_ROWS = [
    # dataset, method, tokens, score, category
    # Scores follow the rounded main-results table and omit the ± values.
    ("MMLU", "Chain", 1.20e5, 83.00, "Fixed MAS"),
    ("MMLU", "Tree", 1.50e5, 81.00, "Fixed MAS"),
    ("MMLU", "Complete Graph", 4.80e5, 82.30, "Fixed MAS"),
    ("MMLU", "Random Graph", 1.70e5, 84.30, "Fixed MAS"),
    ("MMLU", "LLM-Debate", 3.50e5, 85.00, "Debate MAS"),
    ("MMLU", "G-Designer", 1.10e5, 86.90, "Learnable MAS"),
    ("MMLU", "ARG-Designer", 1.30e5, 89.50, "Learnable MAS"),
    ("MMLU", "SAMAS", 9.00e4, 95.50, "Ours"),
    ("AQUA", "Chain", 9.00e4, 87.20, "Fixed MAS"),
    ("AQUA", "Tree", 1.10e5, 88.90, "Fixed MAS"),
    ("AQUA", "Complete Graph", 4.20e5, 84.00, "Fixed MAS"),
    ("AQUA", "Random Graph", 1.50e5, 87.50, "Fixed MAS"),
    ("AQUA", "LLM-Debate", 3.00e5, 90.10, "Debate MAS"),
    ("AQUA", "G-Designer", 1.00e5, 93.10, "Learnable MAS"),
    ("AQUA", "ARG-Designer", 1.10e5, 95.60, "Learnable MAS"),
    ("AQUA", "MPAS", 1.25e5, 89.00, "Learnable MAS"),
    ("AQUA", "SAMAS", 6.534200e6, 97.00, "Ours"),
    ("GSM8K", "Chain", 1.00e5, 88.30, "Fixed MAS"),
    ("GSM8K", "Tree", 1.30e5, 85.20, "Fixed MAS"),
    ("GSM8K", "Complete Graph", 4.50e5, 80.10, "Fixed MAS"),
    ("GSM8K", "Random Graph", 1.60e5, 86.90, "Fixed MAS"),
    ("GSM8K", "LLM-Debate", 3.20e5, 91.40, "Debate MAS"),
    ("GSM8K", "G-Designer", 1.00e5, 93.80, "Learnable MAS"),
    ("GSM8K", "ARG-Designer", 1.10e5, 94.40, "Learnable MAS"),
    ("GSM8K", "MPAS", 1.25e5, 93.20, "Learnable MAS"),
    ("GSM8K", "SAMAS", 5.744854e6, 96.70, "Ours"),
    ("SVAMP", "Chain", 1.00e5, 93.30, "Fixed MAS"),
    ("SVAMP", "Tree", 1.30e5, 93.70, "Fixed MAS"),
    ("SVAMP", "Complete Graph", 4.30e5, 94.50, "Fixed MAS"),
    ("SVAMP", "Random Graph", 1.60e5, 94.10, "Fixed MAS"),
    ("SVAMP", "LLM-Debate", 3.00e5, 96.40, "Debate MAS"),
    ("SVAMP", "G-Designer", 1.00e5, 96.50, "Learnable MAS"),
    ("SVAMP", "ARG-Designer", 1.10e5, 98.90, "Learnable MAS"),
    ("SVAMP", "MPAS", 1.25e5, 95.00, "Learnable MAS"),
    ("SVAMP", "SAMAS", 4.464176e6, 95.80, "Ours"),
]


def load_rows(csv_path: str | None) -> List[Dict[str, object]]:
    if not csv_path:
        return [
            {
                "dataset": dataset,
                "method": method,
                "tokens": float(tokens),
                "score": float(score),
                "category": category,
            }
            for dataset, method, tokens, score, category in DEMO_ROWS
        ]

    rows: List[Dict[str, object]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "method", "tokens", "score"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        for row in reader:
            method = row["method"].strip()
            category = row.get("category", "").strip() or METHOD_CATEGORY.get(method, "Learnable MAS")
            rows.append(
                {
                    "dataset": row["dataset"].strip(),
                    "method": method,
                    "tokens": float(row["tokens"]),
                    "score": float(row["score"]),
                    "category": category,
                }
            )
    return rows


def bubble_area(score: float, min_score: float, max_score: float) -> float:
    """Return a moderate marker area in points^2.

    The old version made marker area proportional to score^2, producing huge
    polygons. Here size is normalized within each subplot, so bubbles remain
    readable while still indicating relative performance.
    """
    if math.isclose(max_score, min_score):
        return 180.0
    normalized = (score - min_score) / (max_score - min_score)
    return 90.0 + normalized * 260.0


def token_formatter(x: float, _pos: int) -> str:
    if x <= 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def choose_xticks(xmin: float, xmax: float) -> List[float]:
    candidates = [1e5, 5e5, 1e6, 5e6, 1e7, 2e7]
    return [x for x in candidates if xmin <= x <= xmax]


def plot(rows: List[Dict[str, object]], output: str, datasets: List[str]) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), constrained_layout=True)
    axes = axes.flatten()

    for ax, dataset in zip(axes, datasets):
        subset = [r for r in rows if r["dataset"] == dataset]
        if not subset:
            ax.set_title(dataset)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        scores = [float(r["score"]) for r in subset]
        tokens_values = [float(r["tokens"]) for r in subset]
        min_score, max_score = min(scores), max(scores)
        xmin, xmax = min(tokens_values) * 0.72, max(tokens_values) * 1.38

        for row in subset:
            method = str(row["method"])
            style = METHOD_STYLE.get(method, {"color": "#333333"})
            tokens = float(row["tokens"])
            score = float(row["score"])
            ax.scatter(
                tokens,
                score,
                s=bubble_area(score, min_score, max_score),
                c=style["color"],
                marker="o",
                alpha=0.78,
                edgecolors="white",
                linewidths=1.0,
                zorder=3,
            )

            dx, dy, ha = DATASET_LABEL_OFFSETS.get((dataset, method), LABEL_OFFSETS.get(method, (5, 5, "left")))
            ax.annotate(
                DISPLAY_NAME.get(method, method),
                (tokens, score),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                ha=ha,
                va="center",
                color="#222222",
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.62},
                clip_on=True,
                zorder=4,
            )

        y_margin = max(1.5, (max_score - min_score) * 0.18)
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(max(0, min_score - y_margin), min(105, max_score + y_margin))
        ax.xaxis.set_major_locator(FixedLocator(choose_xticks(xmin, xmax)))
        ax.xaxis.set_major_formatter(FuncFormatter(token_formatter))
        ax.minorticks_off()
        ax.set_title(dataset, fontweight="bold", pad=3)
        ax.set_xlabel("Token consumption / sample")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.32)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    #fig.suptitle("Performance vs. Token Consumption", y=1.02, fontsize=14, fontweight="bold")

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure-4-style token-performance bubble chart.")
    parser.add_argument("--csv", default=None, help="CSV with columns: dataset,method,tokens,score; optional: category")
    parser.add_argument("--output", default="analysis/token_performance_figure4_style.png")
    parser.add_argument(
        "--datasets",
        default=",".join(DATASETS),
        help="Comma-separated dataset order, default: MMLU,AQUA,GSM8K,SVAMP",
    )
    args = parser.parse_args()

    rows = load_rows(args.csv)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if len(datasets) != 4:
        raise ValueError("This script expects exactly four datasets for the 2x2 panel.")
    plot(rows, args.output, datasets)


if __name__ == "__main__":
    main()

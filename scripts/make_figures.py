"""Generate the figures used in the paper and reports.

Run from the repository root::

    python scripts/make_figures.py

All numbers are read from ``results/*.json``; no values are typed by hand in
the plotting code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"
BASE_COLOR = "#3B6EA8"
MTP_COLOR = "#C05B3B"
GRID_COLOR = "#D9D9D9"


def load(name: str) -> dict:
    with open(RESULTS / name, encoding="utf-8") as handle:
        return json.load(handle)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def grouped_bars(ax, categories, base_values, mtp_values, ylabel, title, fmt="{:.3f}") -> None:
    x = np.arange(len(categories))
    width = 0.36
    bars_base = ax.bar(x - width / 2, base_values, width, label="Base NTP", color=BASE_COLOR)
    bars_mtp = ax.bar(x + width / 2, mtp_values, width, label="Standard MTP", color=MTP_COLOR)
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for bars in (bars_base, bars_mtp):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                fmt.format(height),
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )


def main() -> None:
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    base_val = load("base_results.json")
    mtp_val = load("mtp_results.json")
    base_test = load("base_test_results.json")
    mtp_test = load("mtp_test_results.json")
    gradient = load("gradient_diagnostics_notebook.json")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    grouped_bars(
        axes[0],
        ["Validation", "Test"],
        [base_val["loss"], base_test["loss"]],
        [mtp_val["loss"], mtp_test["loss"]],
        "Cross-entropy loss",
        "(a) Loss (lower is better)",
        fmt="{:.4f}",
    )
    grouped_bars(
        axes[1],
        ["Validation", "Test"],
        [base_val["perplexity"], base_test["perplexity"]],
        [mtp_val["perplexity"], mtp_test["perplexity"]],
        "Perplexity",
        "(b) Perplexity (lower is better)",
        fmt="{:.2f}",
    )
    axes[0].set_ylim(3.10, 3.32)
    axes[1].set_ylim(22.5, 27.0)
    for ax in axes:
        ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Primary-head language-modelling quality after one epoch", fontweight="bold", y=1.02)
    fig.savefig(FIGURES / "quality_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    grouped_bars(
        ax,
        ["Validation", "Test"],
        [base_val["top1_acc"] * 100, base_test["top1_acc"] * 100],
        [mtp_val["top1_acc"] * 100, mtp_test["top1_acc"] * 100],
        "Top-1 accuracy (%)",
        "Next-token top-1 accuracy (primary head)",
        fmt="{:.2f}",
    )
    ax.set_ylim(38.0, 43.0)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIGURES / "accuracy_comparison.png")
    plt.close(fig)

    # Compact three-panel version used in the paper.  Keeping loss, perplexity,
    # and accuracy in one figure avoids an awkward page break between figures.
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
    grouped_bars(
        axes[0],
        ["Val", "Test"],
        [base_val["loss"], base_test["loss"]],
        [mtp_val["loss"], mtp_test["loss"]],
        "Loss",
        "(a) Cross-entropy loss",
        fmt="{:.3f}",
    )
    grouped_bars(
        axes[1],
        ["Val", "Test"],
        [base_val["perplexity"], base_test["perplexity"]],
        [mtp_val["perplexity"], mtp_test["perplexity"]],
        "Perplexity",
        "(b) Perplexity",
        fmt="{:.2f}",
    )
    grouped_bars(
        axes[2],
        ["Val", "Test"],
        [base_val["top1_acc"] * 100, base_test["top1_acc"] * 100],
        [mtp_val["top1_acc"] * 100, mtp_test["top1_acc"] * 100],
        "Top-1 accuracy (%)",
        "(c) Top-1 accuracy",
        fmt="{:.2f}",
    )
    axes[0].set_ylim(3.10, 3.32)
    axes[1].set_ylim(22.5, 27.0)
    axes[2].set_ylim(38.0, 43.0)
    for ax in axes:
        ax.legend(frameon=False, loc="upper left", fontsize=8)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "paper_quality_panel.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    labels = ["Base NTP", "Standard MTP"]
    colors = [BASE_COLOR, MTP_COLOR]
    for ax, values, ylabel, title, fmt in (
        (axes[0], [base_val["train_time_s"], mtp_val["train_time_s"]], "Seconds", "(a) Training time", "{:.1f}"),
        (axes[1], [base_val["peak_mem_GB"], mtp_val["peak_mem_GB"]], "GB", "(b) Peak GPU memory", "{:.2f}"),
    ):
        bars = ax.bar(labels, values, color=colors, width=0.55)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values):
            ax.annotate(
                fmt.format(value),
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    axes[0].set_ylim(0, 420)
    axes[1].set_ylim(0, 8.0)
    fig.suptitle("Measured training overhead (one epoch)", fontweight="bold", y=1.03)
    fig.savefig(FIGURES / "efficiency_comparison.png")
    plt.close(fig)

    layers = gradient["layers"]
    indices = [entry["layer"] for entry in layers]
    cosine = [entry["mean_cosine"] for entry in layers]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.plot(indices, cosine, marker="o", color="#4E4E4E", linewidth=1.4, markersize=4, label="Mean cosine")
    ax.axhline(0.0, color="#B23A3A", linewidth=1.0, linestyle="--", label="Conflict threshold")
    ax.set_xlabel("Transformer block index")
    ax.set_ylabel("Mean gradient cosine similarity")
    ax.set_title("Exploratory gradient alignment in the saved notebook output", loc="left", fontweight="bold")
    ax.set_xticks(indices)
    ax.grid(color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(FIGURES / "gradient_alignment.png")
    plt.close(fig)

    print(f"wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()

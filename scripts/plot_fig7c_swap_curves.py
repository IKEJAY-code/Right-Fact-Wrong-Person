#!/usr/bin/env python3
"""Reproduce Figure 7c (10-model reversed 3D query steering swap dose-response curves).

Usage:
    python3 scripts/plot_fig7c_swap_curves.py --out fig7c_reproduced.png
"""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = [
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("qwen3_14b", "Qwen3-14B"),
    ("qwen3_32b", "Qwen3-32B"),
    ("qwen25_7b_instruct", "Qwen2.5-7B"),
    ("gemma3_4b_it", "Gemma3-4B"),
    ("gemma3_12b_it", "Gemma3-12B"),
    ("gemma3_27b_it", "Gemma3-27B"),
    ("qwen35_4b", "Qwen3.5-4B"),
    ("qwen35_9b", "Qwen3.5-9B"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="fig7c_reproduced.png", help="Output image path")
    args = parser.parse_args()

    data_path = Path(__file__).resolve().parent.parent / "data" / "v_fixed_geometry_10models.json"
    geom = json.loads(data_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 5, figsize=(12.5, 4.2), sharex=True, sharey=True)
    colors = ["#A93226", "#E5B567", "#CBD5E1", "#7FA6C9"]
    labels = [
        "Exact swap (1st ↔ 2nd)",
        "Single-answer convergence",
        "Other",
        "Both correct (separate)",
    ]

    for ax, (mk, title) in zip(axes.flat, MODEL_ORDER):
        curve = sorted(geom["models"][mk]["swap_dose_curve"], key=lambda x: float(x["alpha"]))
        xs = np.array([float(pt["alpha"]) for pt in curve])
        y_swap = np.array([int(pt["exact_swap"]) for pt in curve])
        y_conv = np.array([int(pt["both_A"]) + int(pt["both_B"]) for pt in curve])
        y_other = np.array([int(pt["other"]) for pt in curve])
        y_ok = np.array([int(pt["both_correct"]) for pt in curve])

        ax.stackplot(xs, y_swap, y_conv, y_other, y_ok, colors=colors, alpha=0.95)
        ax.axvline(0.0, color="#1E293B", lw=0.8, ls="--", alpha=0.6)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlim(-3, 5)
        ax.set_ylim(0, 400)
        ax.set_xticks([-3, 0, 3, 5])
        ax.set_xticklabels(["-3", "0", "+3", "+5"], fontsize=8)
        ax.text(
            -2.7, 32, f"Swap@+5: {y_swap[-1]}",
            fontsize=7.5, fontweight="bold", color="#7F1D1D",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#A93226", alpha=0.9),
        )

    axes[0, 0].set_ylabel("Pairs (out of 400)", fontsize=9)
    axes[1, 0].set_ylabel("Pairs (out of 400)", fontsize=9)
    fig.supxlabel("Reversed 3D query strength α (α ≤ 0: reinforce own slot | α > 0: steer toward partner's slot)", fontsize=9.5)
    fig.legend(labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(args.out, dpi=220)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

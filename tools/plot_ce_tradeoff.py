#!/usr/bin/env python3
"""
Plot VLN-CE SR vs. mean collision for baseline / plugin / S++ settings.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from pathlib import Path

# Data from val_unseen test-half (100 episodes)
POINTS = [
    ("Baseline", 1.10, 0.28, "#2E86AB"),
    ("Plugin", 23.30, 0.46, "#C0392B"),
    ("S++ α=0.10", 1.10, 0.28, "#7F8C8D"),
    ("S++ α=0.20", 5.10, 0.32, "#27AE60"),
    ("S++ α=0.30", 5.29, 0.37, "#1F7A8C"),
    ("S++ α=0.40", 9.16, 0.44, "#F39C12"),
]


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )
    fig, ax = plt.subplots(figsize=(4.5, 3.2))

    for label, collision, sr, color in POINTS:
        ax.scatter(
            collision,
            sr,
            color=color,
            s=60,
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
        ax.annotate(
            label,
            (collision, sr),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=9,
        )

    ax.set_xlabel("Mean Collision (↓)")
    ax.set_ylabel("Success Rate (↑)")
    ax.set_title("VLN-CE Trade-off: Collision vs. SR")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_xlim(0, 25)
    ax.set_ylim(0.25, 0.5)
    fig.tight_layout()
    out_dir = Path("figs")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "ce_tradeoff.png", dpi=300)
    fig.savefig(out_dir / "ce_tradeoff.pdf")
    print("Figure saved to figs/ce_tradeoff.(png|pdf)")


if __name__ == "__main__":
    main()

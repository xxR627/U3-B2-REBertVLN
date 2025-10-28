#!/usr/bin/env python3
"""Generate analysis figures for entropy, Δp, and runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np


def _load_dump(path: Path) -> List[dict]:
    entries = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _eligible(entries: List[dict]) -> List[dict]:
    return [e for e in entries if e.get("eligible", 0) == 1]


def _plot_entropy(entries: List[dict], out_path: Path) -> None:
    h_before = [float(e.get("H_before", 0.0)) for e in entries]
    h_pano = [float(e.get("H_pano", 0.0)) for e in entries]
    plt.figure(figsize=(6, 4))
    bins = 30
    plt.hist(h_before, bins=bins, alpha=0.6, label="H_before")
    plt.hist(h_pano, bins=bins, alpha=0.6, label="H_pano")
    mean_before = np.mean(h_before)
    mean_pano = np.mean(h_pano)
    plt.title("Entropy Distribution")
    plt.xlabel("Entropy")
    plt.ylabel("Count")
    plt.legend()
    plt.text(0.95, 0.95, f"mean_before={mean_before:.3f}\nmean_pano={mean_pano:.3f}", transform=plt.gca().transAxes, ha="right", va="top", fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def _plot_delta(entries: List[dict], out_path: Path) -> None:
    delta_p = [float(e.get("delta_p_top1", 0.0)) for e in entries]
    plt.figure(figsize=(6, 4))
    plt.hist(delta_p, bins=30, color="#4c72b0", alpha=0.8)
    mean_dp = np.mean(delta_p)
    median_dp = np.median(delta_p)
    plt.title(f"Δp_top1 Distribution (mean={mean_dp:.3f}, median={median_dp:.3f})")
    plt.xlabel("Δp_top1")
    plt.ylabel("Count")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def _plot_runtime(baseline: List[float], rerank: List[float], out_path: Path) -> None:
    seeds = range(len(baseline))
    plt.figure(figsize=(6, 4))
    width = 0.35
    plt.bar([s - width / 2 for s in seeds], baseline, width=width, label="Baseline")
    plt.bar([s + width / 2 for s in seeds], rerank, width=width, label="U3-B2")
    for s, b in zip(seeds, baseline):
        plt.text(s - width / 2, b + 1, f"{b:.1f}", ha="center", va="bottom", fontsize=8)
    for s, r in zip(seeds, rerank):
        plt.text(s + width / 2, r + 1, f"{r:.1f}", ha="center", va="bottom", fontsize=8)
    ratios = [r / b for r, b in zip(rerank, baseline) if b]
    ratio_mean = np.mean(ratios) if ratios else float("nan")
    plt.xticks(list(seeds), [str(s) for s in seeds])
    plt.xlabel("Seed")
    plt.ylabel("Wall time (s)")
    plt.title(f"Runtime per seed (mean ratio = {ratio_mean:.2f}×)")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def _write_figs_md(out_path: Path, entropy_fig: Path, delta_fig: Path, runtime_fig: Path) -> None:
    content = "\n".join(
        [
            "## Figures",
            f"![Entropy]({entropy_fig.name})",
            f"![Delta P]({delta_fig.name})",
            f"![Runtime]({runtime_fig.name})",
            "",
        ]
    )
    out_path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analysis figures")
    parser.add_argument("--dump", required=True)
    parser.add_argument("--baseline-times", nargs="+", type=float, required=True)
    parser.add_argument("--b2-times", nargs="+", type=float, required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    entries = _load_dump(Path(args.dump))
    eligible = _eligible(entries)
    if not eligible:
        raise RuntimeError("No eligible entries found for plotting")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entropy_fig = out_dir / "fig_entropy.png"
    delta_fig = out_dir / "fig_delta_p.png"
    runtime_fig = out_dir / "fig_runtime.png"

    _plot_entropy(eligible, entropy_fig)
    _plot_delta(eligible, delta_fig)
    _plot_runtime(args.baseline_times, args.b2_times, runtime_fig)
    _write_figs_md(out_dir / "figs.md", entropy_fig, delta_fig, runtime_fig)
    print(f"Figures written to {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Scatter plots for ablation tables (runtime vs SR, flips vs SR, etc.)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from plot_style import set_paper_style

MARKER_MAP = {
    "Baseline": "o",
    "U3-B2": "s",
    "U3-B2 + S++": "^",
}
POINT_COLOR = "#1D3A8A"
LABEL_SHORT = {
    "Baseline (no overrides)": "Baseline",
    "DUET Baseline": "Baseline",
    "DUET + U3-B2 (wide)": "U3-B2",
    "U3-B2 only (wide)": "U3-B2",
    "U3-B2 + S++ (α=0.10)": "U3-B2 + S++",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot scatter charts from ablation table JSON.")
    parser.add_argument("--table", help="Path to JSON table produced by collect_ablation.")
    parser.add_argument("--x", default="RuntimeX", help="Column name for x-axis (default: RuntimeX).")
    parser.add_argument("--y", default="SR", help="Column name for y-axis (default: SR).")
    parser.add_argument("--out", help="Output PNG path when --table is provided.")
    parser.add_argument("--title", help="Optional title override.")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--config", type=str, default="configs/ablation_entries.json", help="Config used for default tables.")
    parser.add_argument("--out-dir", type=str, default="figs", help="Directory for default outputs.")
    return parser.parse_args()


def _get(row: dict, key: str) -> Optional[float]:
    value = row.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def plot_table(table_path: Path, x_key: str, y_key: str, out_path: Path, title: str | None, dpi: int) -> None:
    data = json.loads(table_path.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    xs = []
    ys = []
    labels = []
    for row in rows:
        x = _get(row, x_key)
        y = _get(row, y_key)
        if x is None or y is None:
            continue
        xs.append(x)
        ys.append(y)
        labels.append(row.get("Method", ""))
    if not xs:
        raise SystemExit(f"No valid points for ({x_key}, {y_key}) in {table_path}")

    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    used_labels = set()
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_margin = max((x_max - x_min) * 0.08, 0.01)
    y_margin = max((y_max - y_min) * 0.08, 0.01)
    ax.set_xlim(x_min - x_margin, x_max + x_margin)
    ax.set_ylim(y_min - y_margin, y_max + y_margin)

    for idx, (x, y, full_label) in enumerate(zip(xs, ys, labels)):
        short = LABEL_SHORT.get(full_label, full_label)
        marker = MARKER_MAP.get(short, "o")
        ax.scatter(
            [x],
            [y],
            color=POINT_COLOR,
            s=36,
            marker=marker,
            edgecolor="#ffffff",
            linewidth=0.4,
        )
        if short not in used_labels:
            ax.annotate(
                short,
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                color=POINT_COLOR,
            )
            used_labels.add(short)

    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    subtitle = title or data.get("title", "Ablation")
    ax.set_title(f"{subtitle}: {y_key}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_ablation_runtime] wrote {out_path}")


def main() -> None:
    args = parse_args()
    set_paper_style()
    if args.table:
        if not args.out:
            raise SystemExit("--out is required when --table is specified.")
        plot_table(Path(args.table), args.x, args.y, Path(args.out), args.title, args.dpi)
        return

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    duet_cfg = config.get("duet_modules")
    if not duet_cfg:
        raise SystemExit("duet_modules not found in ablation config; specify --table manually.")
    table_path = Path(f"{duet_cfg['out']}.json")
    out_dir = Path(args.out_dir)
    plot_table(table_path, "RuntimeX", "SR", out_dir / "ablation_duet_runtime_sr.png", duet_cfg.get("title"), args.dpi)
    plot_table(
        table_path,
        "FlipAcceptPct",
        "SR",
        out_dir / "ablation_duet_flip_sr.png",
        duet_cfg.get("title") + " (Flip%)",
        args.dpi,
    )


if __name__ == "__main__":
    main()

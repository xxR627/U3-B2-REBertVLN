#!/usr/bin/env python3
"""Plot grouped bar charts for SOTA tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt

from plot_style import set_paper_style

BASE_COLOR = "#B7C6E6"
U3_COLOR = "#5B8FF9"
SPP_COLOR = "#1D3A8A"


def color_for_method(name: str, idx: int) -> str:
    lowered = name.lower()
    if "s++" in lowered:
        return SPP_COLOR
    if "u3-b2" in lowered or "u3b2" in lowered:
        return U3_COLOR
    if "baseline" in lowered:
        return BASE_COLOR
    palette = [BASE_COLOR, U3_COLOR, SPP_COLOR]
    return palette[idx % len(palette)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot SR/SPL bars from SOTA tables.")
    parser.add_argument("--table", help="Path to a specific table JSON.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["SR", "SPL"],
        help="Metrics to plot when --table is provided.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sota_entries.json",
        help="SOTA config used to locate default tables.",
    )
    parser.add_argument("--out-dir", default="figs", help="Directory to store images.")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def format_value(value: float) -> str:
    return f"{value:.3f}"


def tables_from_config(cfg_path: Path) -> List[tuple[Path, Sequence[str], str]]:
    spec = json.loads(cfg_path.read_text(encoding="utf-8"))
    tables: List[tuple[Path, Sequence[str], str]] = []
    for group, cfg in spec.items():
        out_base = cfg.get("out")
        if not out_base:
            continue
        table_json = Path(f"{out_base}.json")
        metrics: Sequence[str] = ["SR"]
        if "rebert" in group.lower():
            metrics = ["SR", "SPL"]
        tables.append((table_json, metrics, cfg.get("title", group)))
    return tables


def plot_table(table_path: Path, metrics: Sequence[str], out_dir: Path, dpi: int, custom_title: str | None = None) -> None:
    data = json.loads(table_path.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    out_dir.mkdir(parents=True, exist_ok=True)

    for metric in metrics:
        names: List[str] = []
        values: List[float] = []
        for row in rows:
            value = row.get(metric)
            if value is None:
                continue
            try:
                values.append(float(value))
                names.append(row.get("Method", ""))
            except (TypeError, ValueError):
                continue
        if not values:
            print(f"[plot_sota_bars] metric {metric} has no numeric values in {table_path}")
            continue
        count = len(values)
        fig, ax = plt.subplots(figsize=(4.0, 2.4))
        x = range(count)
        bars = []
        short_names = []
        for idx, (pos, value, label) in enumerate(zip(x, values, names)):
            lowered = label.lower()
            if "s++" in lowered:
                short = "+U3-B2+S++"
            elif "u3" in lowered:
                short = "+U3-B2"
            else:
                short = "Baseline"
            short_names.append(short)
            bars.append(
                ax.bar(
                    pos,
                    value,
                    color=color_for_method(label, idx),
                    edgecolor="#2C3E50",
                    linewidth=0.8,
                    width=0.4,
                )[0]
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels(short_names, rotation=20, ha="right")
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        y_min = max(0.0, min(values) - 0.01)
        y_max = max(values) + 0.01
        ax.set_ylim(y_min, y_max)
        title = custom_title or data.get("title", data.get("group", "SOTA"))
        ax.set_title(f"{title}: {metric}")
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                format_value(value),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        stem = data.get("group") or data.get("title", "sota")
        out_path = out_dir / f"{stem.lower()}_{metric.lower()}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        print(f"[plot_sota_bars] wrote {out_path}")


def main() -> None:
    args = parse_args()
    set_paper_style()
    out_dir = Path(args.out_dir)
    if args.table:
        plot_table(Path(args.table), args.metrics, out_dir, args.dpi)
        return

    cfg_tables = tables_from_config(Path(args.config))
    if not cfg_tables:
        raise SystemExit("No tables found via config; specify --table explicitly.")
    for table_path, metrics, title in cfg_tables:
        if not table_path.exists():
            raise FileNotFoundError(f"Missing table JSON: {table_path}")
        plot_table(table_path, metrics, out_dir, args.dpi, custom_title=title)


if __name__ == "__main__":
    main()

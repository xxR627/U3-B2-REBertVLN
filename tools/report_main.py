#!/usr/bin/env python3
"""Aggregate baseline and U3-B2 metrics into publication-ready tables."""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Sequence

Metric = Dict[str, float]

REQUIRED_COLS = ("SR", "SPL", "NE", "OSR")
OPTIONAL_COLS = (
    "rerank_used",
    "rerank_flip",
    "rerank_time_ms",
    "wall_time_s",
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    if not rows:
        raise ValueError(f"CSV has no rows: {path}")
    return rows


def _summarize_file(path: Path) -> Dict[str, float]:
    rows = _read_csv(path)
    n = len(rows)
    sums = {col: 0.0 for col in REQUIRED_COLS}
    rerank_used = 0.0
    rerank_flip = 0.0
    rerank_time_ms = 0.0
    wall_time = None
    for row in rows:
        for col in REQUIRED_COLS:
            sums[col] += float(row.get(col, 0.0) or 0.0)
        rerank_used += float(row.get("rerank_used", 0.0) or 0.0)
        rerank_flip += float(row.get("rerank_flip", 0.0) or 0.0)
        rerank_time_ms += float(row.get("rerank_time_ms", 0.0) or 0.0)
        wt = row.get("wall_time_s")
        if wt:
            wall_time = float(wt)
    stats = {f"{col.lower()}": sums[col] / n for col in REQUIRED_COLS}
    stats.update(
        {
            "episodes": float(n),
            "rerank_used_sum": rerank_used,
            "rerank_flip_sum": rerank_flip,
            "rerank_time_mean_ms": rerank_time_ms / n if n else 0.0,
            "wall_time": wall_time,
        }
    )
    return stats


def _collect(pattern: Sequence[str]) -> List[Path]:
    files: List[str] = []
    for pat in pattern:
        files.extend(glob.glob(pat))
    if not files:
        raise FileNotFoundError(f"No files matched patterns: {pattern}")
    return [Path(f) for f in sorted(files)]


def _load_group(patterns: Sequence[str], wall_times: Sequence[float] | None = None) -> List[Dict[str, float]]:
    files = _collect(patterns)
    stats_list = []
    for idx, file in enumerate(files):
        stats = _summarize_file(file)
        if wall_times is not None and idx < len(wall_times):
            stats["wall_time"] = wall_times[idx]
        stats_list.append(stats)
    return stats_list


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    avg = mean(values)
    if len(values) == 1:
        return avg, 0.0
    return avg, pstdev(values)


def _aggregate(stats_list: List[Dict[str, float]]) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for col in ("sr", "spl", "ne", "osr"):
        vals = [s[col] for s in stats_list]
        agg[f"{col}_mean"], agg[f"{col}_std"] = _mean_std(vals)
    total_eps = sum(s["episodes"] for s in stats_list)
    if total_eps == 0:
        raise ValueError("No episodes found when aggregating metrics")
    agg["rerank_used_pct"] = 100.0 * sum(s["rerank_used_sum"] for s in stats_list) / total_eps
    agg["rerank_flip_pct"] = 100.0 * sum(s["rerank_flip_sum"] for s in stats_list) / total_eps
    agg["rerank_time_mean_ms"] = mean([s["rerank_time_mean_ms"] for s in stats_list]) if stats_list else 0.0
    agg["wall_times"] = [s.get("wall_time") for s in stats_list]
    return agg


def _format_value(value: float, std: float = 0.0) -> str:
    if std <= 0.0:
        return f"{value:.3f}"
    return f"{value:.3f} ± {std:.3f}"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _compute_runtime_ratio(baseline_times: Sequence[float], b2_times: Sequence[float]) -> float | None:
    if not baseline_times or not b2_times:
        return None
    pairs = [b2 / base for base, b2 in zip(baseline_times, b2_times) if base]
    if not pairs:
        return None
    return mean(pairs)


def _write_tables(out_dir: Path, rows: List[List[str]], csv_header: List[str]) -> None:
    out_md = out_dir / "main_table.md"
    out_csv = out_dir / "main_table.csv"
    out_tex = out_dir / "main_table.tex"

    # Markdown
    with out_md.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(csv_header) + " |\n")
        f.write("|" + "---|" * len(csv_header) + "\n")
        for row in rows:
            f.write("| " + " | ".join(row) + " |\n")

    # CSV
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(rows)

    # LaTeX
    with out_tex.open("w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l l c c c c c c c}\n")
        f.write(" ".join(["\\toprule\n", " & ".join(csv_header) + " \\\\ \n", "\\midrule\n"]))
        for row in rows:
            f.write(" & ".join(row) + " \\\\ \n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate VLN report tables")
    parser.add_argument("--baseline-unseen", nargs="+", required=True)
    parser.add_argument("--b2-unseen", nargs="+", required=True)
    parser.add_argument("--baseline-seen", nargs="+", required=True)
    parser.add_argument("--b2-seen", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--baseline-unseen-wall-times", nargs="*", type=float)
    parser.add_argument("--b2-unseen-wall-times", nargs="*", type=float)
    parser.add_argument("--baseline-seen-wall-time", type=float)
    parser.add_argument("--b2-seen-wall-time", type=float)
    args = parser.parse_args()

    baseline_unseen_stats = _load_group(args.baseline_unseen, args.baseline_unseen_wall_times)
    b2_unseen_stats = _load_group(args.b2_unseen, args.b2_unseen_wall_times)
    baseline_seen_stats = _load_group(args.baseline_seen, [args.baseline_seen_wall_time] if args.baseline_seen_wall_time else None)
    b2_seen_stats = _load_group(args.b2_seen, [args.b2_seen_wall_time] if args.b2_seen_wall_time else None)

    baseline_unseen = _aggregate(baseline_unseen_stats)
    b2_unseen = _aggregate(b2_unseen_stats)
    baseline_seen = _aggregate(baseline_seen_stats)
    b2_seen = _aggregate(b2_seen_stats)

    unseen_runtime = _compute_runtime_ratio(
        baseline_unseen.get("wall_times", []),
        b2_unseen.get("wall_times", []),
    )
    seen_runtime = _compute_runtime_ratio(
        baseline_seen.get("wall_times", []),
        b2_seen.get("wall_times", []),
    )

    # Validate expected numbers if available
    def _check_close(name: str, value: float, expected: float, tol: float = 1e-6) -> None:
        if math.isfinite(expected) and abs(value - expected) > tol:
            raise AssertionError(f"{name} expected {expected}, got {value}")

    _check_close("Unseen baseline SR", baseline_unseen["sr_mean"], 0.605)
    _check_close("Unseen B2 SR", b2_unseen["sr_mean"], 0.62)
    _check_close("Seen baseline SR", baseline_seen["sr_mean"], 0.685)
    _check_close("Seen B2 SR", b2_seen["sr_mean"], 0.685)

    def _row(split: str, method: str, stats_src: Dict[str, float], stds: bool, runtime: float | None, is_baseline: bool) -> List[str]:
        sr = _format_value(stats_src["sr_mean"], stats_src.get("sr_std", 0.0) if stds else 0.0)
        spl = _format_value(stats_src["spl_mean"], stats_src.get("spl_std", 0.0) if stds else 0.0)
        ne = _format_value(stats_src["ne_mean"], stats_src.get("ne_std", 0.0) if stds else 0.0)
        osr = _format_value(stats_src["osr_mean"], stats_src.get("osr_std", 0.0) if stds else 0.0)
        flip = f"{stats_src['rerank_flip_pct']:.1f}%" if not is_baseline else "0.0%"
        used = f"{stats_src['rerank_used_pct']:.1f}%" if not is_baseline else "0.0%"
        runtime_str = "1.00×" if is_baseline else (f"{runtime:.2f}×" if runtime else "N/A")
        return [split, method, sr, spl, ne, osr, flip, used, runtime_str]

    headers = ["Split", "Method", "SR (↑)", "SPL (↑)", "NE (↓)", "OSR", "flip %", "rerank_used %", "Runtime×"]
    rows = [
        _row("Seen", "Baseline", baseline_seen, False, 1.0, True),
        _row("Seen", "U3-B2", b2_seen, False, seen_runtime, False),
        _row("Unseen", "Baseline", baseline_unseen, True, 1.0, True),
        _row("Unseen", "U3-B2", b2_unseen, True, unseen_runtime, False),
    ]

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    _write_tables(out_dir, rows, headers)
    print(f"Main tables written to {out_dir}")


if __name__ == "__main__":
    main()

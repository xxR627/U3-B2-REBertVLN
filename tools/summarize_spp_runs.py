#!/usr/bin/env python3
"""Summarize multiple S++ runs into a compact markdown table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from report_main import summarize_jsonl_file


def _load_conf(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    data_path = Path(path)
    if not data_path.exists():
        raise SystemExit(f"Conformal config not found: {path}")
    with data_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _format(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _prepare_conf_list(conf_paths: Optional[Sequence[str]], n_runs: int) -> List[Optional[str]]:
    if not conf_paths:
        return [None] * n_runs
    conf_paths = list(conf_paths)
    if len(conf_paths) == 1 and n_runs > 1:
        return conf_paths * n_runs
    if len(conf_paths) != n_runs:
        raise SystemExit("--conf list must have length 1 or match number of --spp-runs")
    return conf_paths


def build_rows(
    baseline_summary: Dict[str, Any],
    run_summaries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    baseline_sr = baseline_summary.get("final_sr", baseline_summary.get("baseline_sr", 0.0)) or 0.0
    rows: List[Dict[str, Any]] = []
    for summary in run_summaries:
        sr = summary.get("final_sr", 0.0) or 0.0
        ne = summary.get("final_ne")
        row = {
            "alpha": summary.get("conf_alpha"),
            "threshold": summary.get("conf_q"),
            "SR": sr,
            "ΔSR": sr - baseline_sr,
            "NE": ne,
            "bad_flip_rate": summary.get("bad_flip_rate"),
            "runtime_x": summary.get("runtime_median", summary.get("runtime_mean")),
            "flips_kept": summary.get("accepted_flips"),
            "coverage_pct": summary.get("flip_accept_pct"),
            "file": summary.get("file"),
        }
        rows.append(row)
    rows.sort(key=lambda r: (float("inf") if r["alpha"] is None else r["alpha"]))
    return rows


def write_markdown(rows: List[Dict[str, Any]], out_path: Optional[str]) -> None:
    header = ["α", "q", "SR", "ΔSR", "NE", "bad_flip_rate", "runtime_x", "flips_kept", "coverage%", "dump"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        coverage = None
        if row.get("coverage_pct") is not None:
            coverage = f"{row['coverage_pct']:.2f}"
        md_row = [
            _format(row.get("alpha")),
            _format(row.get("threshold")),
            _format(row.get("SR")),
            _format(row.get("ΔSR")),
            _format(row.get("NE")),
            _format(row.get("bad_flip_rate")),
            _format(row.get("runtime_x")),
            _format(row.get("flips_kept")),
            coverage if coverage is not None else "N/A",
            row.get("file", "N/A"),
        ]
        lines.append("| " + " | ".join(md_row) + " |")
    content = "\n".join(lines) + "\n"
    if out_path:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    else:
        print(content)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize S++ sweeps.")
    parser.add_argument("--baseline", required=True, help="Baseline (no S++) JSONL path")
    parser.add_argument("--spp-runs", nargs="+", required=True, help="One or more S++ JSONL dumps")
    parser.add_argument("--conf", nargs="*", help="Optional conformal JSONs (1 or same count as --spp-runs)")
    parser.add_argument("--out", type=str, default=None, help="Optional markdown output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_summary = summarize_jsonl_file(Path(args.baseline), conf_data=None)
    conf_list = _prepare_conf_list(args.conf, len(args.spp_runs))
    spp_summaries: List[Dict[str, Any]] = []
    for dump_path, conf_path in zip(args.spp_runs, conf_list):
        conf = _load_conf(conf_path)
        summary = summarize_jsonl_file(Path(dump_path), conf_data=conf)
        spp_summaries.append(summary)

    rows = build_rows(baseline_summary, spp_summaries)
    write_markdown(rows, args.out)


if __name__ == "__main__":
    main()

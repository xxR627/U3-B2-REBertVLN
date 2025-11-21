#!/usr/bin/env python3
"""Build a unified main results table for the paper."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from report_main import summarize_jsonl_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build combined main results table.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sota_entries.json",
        help="SOTA config describing the dumps to include.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="results/main_results_table.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--md-out",
        type=str,
        default="results/main_results_table.md",
        help="Output Markdown table path.",
    )
    return parser.parse_args()


def method_label(name: str) -> str:
    lower = name.lower()
    if "s++" in lower:
        return "U3-B2 + S++"
    if "u3-b2" in lower:
        return "U3-B2"
    return "Baseline"


def format_sr(value: Any) -> str:
    return f"{float(value):.3f}" if value is not None else "N/A"


def format_runtime(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.2f}"


def format_pct(value: Any) -> str:
    if value is None:
        return "0.0%"
    return f"{float(value):.1f}%"


def gather_entries(config_path: Path) -> List[Dict[str, Any]]:
    spec = json.loads(config_path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for backbone, cfg in spec.items():
        entries = cfg.get("entries", [])
        for entry in entries:
            dump_path = Path(entry["dump"])
            if not dump_path.exists():
                raise FileNotFoundError(f"Missing dump for {entry['name']}: {dump_path}")
            conf_data = None
            conf_path = entry.get("conf")
            if conf_path:
                with open(conf_path, "r", encoding="utf-8") as handle:
                    conf_data = json.load(handle)
            summary = summarize_jsonl_file(dump_path, conf_data)
            rows.append(
                {
                    "backbone": backbone.upper() if backbone.lower() == "duet" else "ReBERT",
                    "method": method_label(entry["name"]),
                    "sr": summary.get("final_sr"),
                    "spl": summary.get("final_spl"),
                    "ne": summary.get("final_ne"),
                    "runtime": summary.get("runtime_median", summary.get("runtime_mean", 1.0)) or 1.0,
                    "flip_accept_pct": summary.get("flip_accept_pct", 0.0),
                    "bad_flip_rate": summary.get("bad_flip_rate", 0.0),
                }
            )
    # sort by backbone then desired method order
    order = {"Baseline": 0, "U3-B2": 1, "U3-B2 + S++": 2}
    rows.sort(key=lambda r: (r["backbone"], order.get(r["method"], 99)))
    return rows


def write_outputs(rows: List[Dict[str, Any]], json_path: Path, md_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    headers = [
        "Backbone",
        "Method",
        "SR",
        "SPL",
        "NE",
        "Runtime×",
        "Flip Accept %",
        "Bad Flip Rate",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["backbone"],
                    row["method"],
                    format_sr(row["sr"]),
                    format_sr(row["spl"]),
                    format_sr(row["ne"]),
                    format_runtime(row["runtime"]),
                    format_pct(row["flip_accept_pct"]),
                    format_pct(100 * row["bad_flip_rate"])  # convert to percentage
                    if row["bad_flip_rate"] is not None
                    else "0.0%",
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = gather_entries(Path(args.config))
    json_out = Path(args.json_out)
    md_out = Path(args.md_out)
    write_outputs(rows, json_out, md_out)
    print(f"[main_results] wrote {json_out} and {md_out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Assemble a performance-risk-cost table for the paper.

Inputs:
    * ReBERT/DUET SOTA tables (JSON) generated via collect_sota_tables.py
    * A runtime mapping JSON that maps method names to runtime summary files
      (emitted by summarize_runtime.py)

Output:
    * Markdown table written to --out (default: results/table_cost_r2r.md)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _load_table(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data.get("rows", [])


def _load_runtime_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build performance-risk-cost table for R2R.")
    parser.add_argument("--rebert", type=Path, default=Path("results/rebert_sota_table.json"))
    parser.add_argument("--duet", type=Path, default=Path("results/duet_sota_table.json"))
    parser.add_argument("--runtime-map", type=Path, default=Path("configs/runtime_profiles.json"))
    parser.add_argument("--out", type=Path, default=Path("results/table_cost_r2r.md"))
    args = parser.parse_args()

    all_rows: List[Dict[str, Any]] = []
    all_rows.extend(_load_table(args.rebert))
    all_rows.extend(_load_table(args.duet))

    with args.runtime_map.open("r", encoding="utf-8") as handle:
        runtime_map = json.load(handle)

    table_header = [
        "Method",
        "SR",
        "SPL",
        "NE",
        "BadFlipRate",
        "FlipAcceptPct",
        "ms/episode",
        "VRAM (GB)",
    ]
    lines = ["| " + " | ".join(table_header) + " |", "|" + "---|" * len(table_header)]

    for row in all_rows:
        name = row["Method"]
        sr = row.get("SR")
        spl = row.get("SPL")
        ne = row.get("NE")
        bad = row.get("BadFlipRate")
        flip = row.get("FlipAcceptPct")

        runtime_path = runtime_map.get(name)
        if not runtime_path:
            raise SystemExit(f"No runtime summary mapped for method '{name}'")
        runtime_summary = _load_runtime_summary(Path(runtime_path))
        ms_per_ep = runtime_summary.get("ms_per_episode")
        vram = runtime_summary.get("max_mem_gb")

        line = [
            name,
            _fmt(sr),
            _fmt(spl),
            _fmt(ne),
            _fmt(bad),
            _fmt(flip),
            _fmt(ms_per_ep, digits=2),
            _fmt(vram, digits=2),
        ]
        lines.append("| " + " | ".join(line) + " |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"[make_cost_table] wrote {args.out}")


if __name__ == "__main__":
    main()

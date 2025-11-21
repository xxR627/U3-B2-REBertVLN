#!/usr/bin/env python3
"""Apply an S++ threshold offline by merging rerank and baseline logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline S++ gating for rerank logs.")
    parser.add_argument("--dump", required=True, help="Rerank JSONL dump (without S++).")
    parser.add_argument("--baseline", required=True, help="Baseline JSONL dump (same episodes).")
    parser.add_argument("--score-field", default="cvar_margin", help="Score used for gating.")
    parser.add_argument("--threshold", type=float, required=True, help="Threshold q.")
    parser.add_argument("--alpha", type=float, required=True, help="Target alpha for metadata.")
    parser.add_argument("--out", required=True, help="Output JSONL path.")
    return parser.parse_args()


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_baseline_map(path: str) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    for row in load_rows(path):
        instr = row.get("instr_id")
        if instr:
            mapping[instr] = row
    return mapping


def main() -> None:
    args = parse_args()
    rows = load_rows(args.dump)
    baseline_map = load_baseline_map(args.baseline)
    if not rows:
        raise SystemExit(f"No rows in {args.dump}")
    metric_keys = [
        "SR",
        "SPL",
        "SPL_before",
        "SPL_after",
        "SPL_delta",
        "NE",
        "OSR",
        "path_len_before",
        "path_len_after",
        "loops_removed",
        "stop_distance",
        "mean_entropy",
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            instr = row.get("instr_id")
            base_row = baseline_map.get(instr, {})
            new_row = dict(row)
            score = float(row.get(args.score_field, float("-inf")) or 0.0)
            flip_flag = int(row.get("rerank_flip", row.get("flip_used", 0)) or 0)
            accept = True
            if flip_flag == 1:
                accept = score > args.threshold
            baseline_sr = float(base_row.get("SR", base_row.get("sr", new_row.get("SR", 0.0))) or 0.0)
            final_sr = float(new_row.get("SR", baseline_sr) or baseline_sr)
            if not accept:
                for key in metric_keys:
                    if key in base_row:
                        new_row[key] = base_row[key]
                new_row["SR"] = base_row.get("SR", new_row.get("SR", 0.0))
                new_row["rerank_flip"] = 0
                new_row["conf_pass"] = 0
                final_sr = float(new_row["SR"] or 0.0)
                new_row["final_sr"] = new_row.get("SR", baseline_sr)
                new_row["final_ne"] = base_row.get("NE", base_row.get("final_ne", new_row.get("NE")))
                new_row["final_spl"] = base_row.get("SPL", base_row.get("final_spl", new_row.get("SPL")))
                new_row["collision_final"] = base_row.get(
                    "collision_final",
                    base_row.get("collision_baseline", new_row.get("collision_baseline")),
                )
            else:
                new_row["conf_pass"] = 1
                if "final_sr" not in new_row or new_row["final_sr"] is None:
                    new_row["final_sr"] = final_sr
                if "final_ne" not in new_row or new_row["final_ne"] is None:
                    new_row["final_ne"] = new_row.get("NE")
                if "final_spl" not in new_row or new_row["final_spl"] is None:
                    new_row["final_spl"] = new_row.get("SPL")
                if "collision_final" not in new_row or new_row["collision_final"] is None:
                    new_row["collision_final"] = new_row.get("collision_final", new_row.get("collision_baseline"))
            new_row["conf_alpha"] = args.alpha
            new_row["conf_threshold"] = args.threshold
            new_row["flip_is_good"] = 1 if final_sr >= baseline_sr else 0
            handle.write(json.dumps(new_row, ensure_ascii=False) + "\n")
    print(f"[apply_spp_threshold] wrote {out_path}")


if __name__ == "__main__":
    main()

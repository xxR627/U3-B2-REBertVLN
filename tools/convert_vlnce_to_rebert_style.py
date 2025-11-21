#!/usr/bin/env python3
"""Convert VLN-CE logs into the schema used by report_main/tune_spp_threshold."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import IO, Iterable, Optional


def _open_input(path: str) -> Iterable[str]:
    if path == "-":
        return sys.stdin
    return Path(path).open("r", encoding="utf-8")


def _open_output(path: str) -> IO[str]:
    if path == "-":
        return sys.stdout
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    return dst.open("w", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert VLN-CE JSONL to AGE/S++ schema")
    parser.add_argument(
        "--input",
        default="-",
        help="VLN-CE JSONL (\"-\" for stdin) containing baseline/flip metrics",
    )
    parser.add_argument(
        "--output",
        default="-",
        help="Destination JSONL for rerank/plugin records (\"-\" for stdout)",
    )
    parser.add_argument(
        "--baseline-output",
        help="Optional JSONL path for baseline-only records aligned with --output",
    )
    return parser.parse_args()


def _to_float(value: object, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def main() -> None:
    args = parse_args()
    lines = _open_input(args.input)
    sink = _open_output(args.output)
    baseline_sink: Optional[IO[str]] = _open_output(args.baseline_output) if args.baseline_output else None
    wrote = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        episode_id = row.get("episode_id")
        if episode_id is None:
            continue
        instr_id = str(episode_id)
        split = row.get("split")

        success_base = _to_float(row.get("success_base"))
        success_flip = _to_float(row.get("success_flip"))
        ne_base = _to_float(row.get("ne_base"))
        ne_flip = _to_float(row.get("ne_flip"))
        spl_base = _to_float(row.get("spl_base"))
        spl_flip = _to_float(row.get("spl_flip"))
        collision_base = _to_float(row.get("collision_base"), 0.0)
        collision_flip = _to_float(row.get("collision_flip"))
        risk_score = _to_float(row.get("risk_score"))
        risk_base = _to_float(row.get("risk_score_base"))

        has_flip = success_flip is not None
        final_sr = success_flip if has_flip else success_base
        final_ne = ne_flip if has_flip else ne_base
        final_spl = spl_flip if has_flip else spl_base
        final_collision = collision_flip if has_flip else collision_base

        flip_used = 1 if has_flip else 0
        collision_safe = True
        bad_flip = 0
        if has_flip and collision_flip is not None and collision_base is not None:
            bad_flip = 1 if collision_flip > collision_base else 0
            collision_safe = collision_flip <= collision_base
        success_gain = (
            True
            if (success_flip is not None and success_base is not None and success_flip >= success_base)
            else False
        )
        flip_is_good = 1 if has_flip and success_gain and collision_safe else 0

        spp_score = -risk_score if risk_score is not None else None

        record = {
            "episode_id": episode_id,
            "instr_id": instr_id,
            "split": split,
            "baseline_sr": success_base,
            "baseline_ne": ne_base,
            "baseline_spl": spl_base,
            "collision_baseline": collision_base,
            "final_sr": final_sr,
            "final_ne": final_ne,
            "final_spl": final_spl,
            "collision_final": final_collision,
            "SR": final_sr,
            "NE": final_ne,
            "SPL": final_spl,
            "flip_used": flip_used,
            "rerank_flip": flip_used,
            "rerank_used": flip_used,
            "flip_is_good": flip_is_good,
            "bad_flip": bad_flip,
            "spp_score": spp_score,
            "risk_score": risk_score,
            "risk_score_base": risk_base,
            "collision_flip": collision_flip,
        }
        sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        if baseline_sink:
            baseline_record = {
                "episode_id": episode_id,
                "instr_id": instr_id,
                "split": split,
                "baseline_sr": success_base,
                "baseline_ne": ne_base,
                "baseline_spl": spl_base,
                "collision_baseline": collision_base,
                "final_sr": success_base,
                "final_ne": ne_base,
                "final_spl": spl_base,
                "collision_final": collision_base,
                "SR": success_base,
                "NE": ne_base,
                "SPL": spl_base,
                "flip_used": 0,
                "rerank_flip": 0,
                "rerank_used": 0,
                "flip_is_good": 0,
                "bad_flip": 0,
                "spp_score": None,
                "risk_score": risk_base,
                "risk_score_base": risk_base,
            }
            baseline_sink.write(json.dumps(baseline_record, ensure_ascii=False) + "\n")
        if sink is sys.stdout:
            sink.flush()
        wrote += 1
    if sink is not sys.stdout:
        sink.close()
    if baseline_sink and baseline_sink is not sys.stdout:
        baseline_sink.close()
    print(f"[convert_vlnce] wrote {wrote} rows to {args.output}")
    if baseline_sink:
        print(f"[convert_vlnce] baseline dump written to {args.baseline_output}")


if __name__ == "__main__":
    main()

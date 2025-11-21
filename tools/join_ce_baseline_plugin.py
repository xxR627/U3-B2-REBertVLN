#!/usr/bin/env python3
"""Join VLN-CE baseline and plugin JSONLs by episode_id."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple


def read_jsonl(path: Path) -> Dict[str, dict]:
    data: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            episode_id = record.get("episode_id")
            if not episode_id:
                continue
            data[episode_id] = record
    return data


def maybe_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def join_records(
    baseline: Dict[str, dict],
    plugin: Dict[str, dict],
    method_name: str,
) -> Iterable[dict]:
    ids = sorted(set(baseline.keys()) & set(plugin.keys()))
    if not ids:
        raise RuntimeError("No overlapping episode_ids between baseline and plugin files.")

    for episode_id in ids:
        base = baseline[episode_id]
        flip = plugin[episode_id]
        split = base.get("split") or flip.get("split") or ""
        risk_base = maybe_float(base.get("risk_score"))
        risk_flip = maybe_float(flip.get("risk_score"))
        yield {
            "episode_id": episode_id,
            "split": split,
            "method": method_name,
            "success_base": maybe_float(base.get("success") or base.get("success_base")),
            "ne_base": maybe_float(base.get("ne") or base.get("ne_base")),
            "collision_base": maybe_float(base.get("collision") or base.get("collision_base")),
            "spl_base": maybe_float(base.get("spl") or base.get("spl_base")),
            "success_flip": maybe_float(flip.get("success") or flip.get("success_flip")),
            "ne_flip": maybe_float(flip.get("ne") or flip.get("ne_flip")),
            "collision_flip": maybe_float(flip.get("collision") or flip.get("collision_flip")),
            "spl_flip": maybe_float(flip.get("spl") or flip.get("spl_flip")),
            "risk_score": risk_flip,
            "risk_score_base": risk_base,
            "risk_score_flip": risk_flip,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Join VLN-CE baseline/plugin JSONLs for downstream S++ tooling."
    )
    parser.add_argument("--baseline", required=True, help="Baseline JSONL file")
    parser.add_argument("--plugin", required=True, help="Plugin JSONL file")
    parser.add_argument(
        "--out", required=True, help="Destination JSONL containing joined records"
    )
    parser.add_argument(
        "--method-name",
        default="ce_cma_noearlystop",
        help="Method name stored in the joined records",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_path = Path(args.baseline).expanduser().resolve()
    plugin_path = Path(args.plugin).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    baseline = read_jsonl(baseline_path)
    plugin = read_jsonl(plugin_path)
    records = list(join_records(baseline, plugin, args.method_name))

    with out_path.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[join_ce] wrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()

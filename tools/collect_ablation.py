#!/usr/bin/env python3
"""Generate ablation tables (modules / signals) from JSONL dumps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from table_utils import TableBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect ablation tables.")
    parser.add_argument(
        "--spec",
        type=str,
        default="configs/ablation_entries.json",
        help="Path to JSON spec describing ablation entries.",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        help="Optional subset of groups defined in the spec.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print JSON payloads for convenience.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec_path = Path(args.spec)
    if not spec_path.exists():
        raise FileNotFoundError(f"Ablation spec not found: {spec_path}")
    with spec_path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)
    builder = TableBuilder(spec, base_dir=spec_path.parent.parent)
    groups = builder.build(groups=args.groups)
    payloads = []
    for group in groups:
        group.write_outputs()
        payloads.append(group.to_dict())
        print(f"[collect_ablation] wrote {group.out_prefix.with_suffix('.md')}")
    if args.print_json:
        print(json.dumps(payloads, indent=2))


if __name__ == "__main__":
    main()

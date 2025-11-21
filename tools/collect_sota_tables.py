#!/usr/bin/env python3
"""Generate SOTA comparison tables for ReBERT / DUET."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from table_utils import TableBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect SOTA tables from JSONL dumps.")
    parser.add_argument(
        "--spec",
        type=str,
        default="configs/sota_entries.json",
        help="Path to JSON spec describing SOTA entries.",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        help="Optional subset of group names to materialize (default: all groups in spec).",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print table JSON payloads to stdout after writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec_path = Path(args.spec)
    if not spec_path.exists():
        raise FileNotFoundError(f"Spec file not found: {spec_path}")
    with spec_path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)
    builder = TableBuilder(spec, base_dir=spec_path.parent.parent)
    groups = builder.build(groups=args.groups)
    payloads = []
    for group in groups:
        group.write_outputs()
        payload = group.to_dict()
        payloads.append(payload)
        print(f"[collect_sota] wrote {group.out_prefix.with_suffix('.md')}")
    if args.print_json:
        print(json.dumps(payloads, indent=2))


if __name__ == "__main__":
    main()

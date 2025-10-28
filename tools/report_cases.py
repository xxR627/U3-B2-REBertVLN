#!/usr/bin/env python3
"""Generate qualitative case cards from rerank dumps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

Case = Dict[str, float]


def _load_dump(path: Path) -> List[Dict[str, float]]:
    entries: List[Dict[str, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _load_summary(path: Path | None) -> Dict[str, Dict[str, float]]:
    if path is None or not path.exists():
        return {}
    import csv

    mapping: Dict[str, Dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            instr = row.get("instr_id")
            if not instr:
                continue
            try:
                path_before = float(row.get("path_len_before", row.get("path_before", 0.0)) or 0.0)
                path_after = float(row.get("path_len_after", row.get("path_after", 0.0)) or 0.0)
            except ValueError:
                path_before = path_after = 0.0
            mapping[instr] = {
                "path_before": path_before,
                "path_after": path_after,
            }
    return mapping


def _format_case(title: str, entry: Dict[str, float], summary: Dict[str, Dict[str, float]]) -> str:
    instr = entry.get("instr_id", "unknown")
    t_star = entry.get("worst_step", entry.get("t_star", -1))
    h_before = float(entry.get("H_before", 0.0))
    h_pano = float(entry.get("H_pano", 0.0))
    delta_p = float(entry.get("delta_p_top1", 0.0))
    s_beam = float(entry.get("S_beam", 0.0))
    s_final = float(entry.get("S_final", 0.0))
    info = summary.get(instr, {})
    path_before = info.get("path_before")
    path_after = info.get("path_after")
    pb_str = f"{path_before:.2f}" if path_before is not None else "n/a"
    pa_str = f"{path_after:.2f}" if path_after is not None else "n/a"

    explanation_parts = []
    delta_h = h_before - h_pano
    if entry.get("eligible", 1):
        explanation_parts.append(f"entropy drop {delta_h:.3f}")
        explanation_parts.append(f"Δp {delta_p:.3f}")
        if entry.get("length_penalty"):
            explanation_parts.append("length prior nudged selection")
    else:
        if delta_p < 0.02:
            explanation_parts.append("rejected: Δp below gate")
        elif delta_h <= 0:
            explanation_parts.append("rejected: entropy not improved")
        else:
            explanation_parts.append("rejected by eps guard")
    explanation = ", ".join(explanation_parts)

    lines = [f"### {title}\n"]
    lines.append("| Field | Value |\n|---|---|\n")
    lines.append(f"| instr_id | {instr} |\n")
    lines.append(f"| t* | {int(t_star)} |\n")
    lines.append(f"| H_before → H_pano | {h_before:.3f} → {h_pano:.3f} |\n")
    lines.append(f"| Δp_top1 | {delta_p:.3f} |\n")
    lines.append(f"| S_beam → S_final | {s_beam:.3f} → {s_final:.3f} |\n")
    lines.append(f"| path_before → path_after (m) | {pb_str} → {pa_str} |\n\n")
    lines.append(f"_Explanation_: {explanation}.\n\n")
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate qualitative case cards")
    parser.add_argument("--dump", nargs="+", required=True, help="Dump JSONL files")
    parser.add_argument("--summary-csv", help="CSV with path statistics", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    entries: List[Dict[str, float]] = []
    for dump_path in args.dump:
        entries.extend(_load_dump(Path(dump_path)))
    summary = _load_summary(Path(args.summary_csv) if args.summary_csv else None)

    successes = [
        e
        for e in entries
        if e.get("chosen") == 1 and int(e.get("idx", 0)) != 0 and e.get("eligible", 1) == 1 and e.get("H_pano", 1e9) < e.get("H_before", 0.0)
        and float(e.get("delta_p_top1", 0.0)) >= 0.02
    ]
    successes.sort(key=lambda e: float(e.get("S_final", 0.0)) - float(e.get("S_beam", 0.0)), reverse=True)
    success_cases = successes[:2]

    rejected = [
        e
        for e in entries
        if e.get("eligible", 1) == 0 and e.get("H_pano", 0.0) < e.get("H_before", 0.0)
        and float(e.get("delta_p_top1", 0.0)) < 0.02
    ]
    reject_case = rejected[0] if rejected else None

    out_lines: List[str] = ["## Qualitative Cases\n\n"]
    if not success_cases:
        raise RuntimeError("No qualifying flip cases found")
    for idx, case in enumerate(success_cases, 1):
        out_lines.append(_format_case(f"Flip Case #{idx}", case, summary))
    if reject_case:
        out_lines.append(_format_case("Rejected Case", reject_case, summary))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines), encoding="utf-8")
    print(f"Case report written to {out_path}")


if __name__ == "__main__":
    main()

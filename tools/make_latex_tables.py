#!/usr/bin/env python3
"""Generate LaTeX tables for SOTA/cost/ablation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Sequence


def _fmt(value: object, digits: int = 3) -> str:
    if value in (None, "", "N/A"):
        return "N/A"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{val:.{digits}f}"


def _write_table(headers: Sequence[str], rows: Iterable[Sequence[str] | None], caption: str, label: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\begin{tabular}{" + " ".join(["l"] + ["c"] * (len(headers) - 1)) + "}\n")
        f.write("\\toprule\n")
        f.write(" & ".join(headers) + " \\\\\n")
        f.write("\\midrule\n")
        for row in rows:
            if row is None:
                f.write("\\midrule\n")
                continue
            f.write(" & ".join(row) + " \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write(f"\\label{{{label}}}\n")
        f.write("\\end{table}\n")


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sota_mode(args: argparse.Namespace) -> None:
    rebert = _load_json(Path("results/rebert_sota_table.json"))
    duet = _load_json(Path("results/duet_sota_table.json"))
    headers = ["Method", "SR", "SPL", "NE", "OSR", "Runtime×", "BadFlipRate", "FlipAcceptPct"]
    rows: List[Sequence[str] | None] = []
    for row in rebert["rows"]:
        rows.append(
            [
                row["Method"],
                _fmt(row.get("SR")),
                _fmt(row.get("SPL")),
                _fmt(row.get("NE")),
                _fmt(row.get("OSR")),
                _fmt(row.get("RuntimeX")),
                _fmt(row.get("BadFlipRate")),
                _fmt(row.get("FlipAcceptPct")),
            ]
        )
    rows.append(None)
    for row in duet["rows"]:
        rows.append(
            [
                row["Method"],
                _fmt(row.get("SR")),
                _fmt(row.get("SPL")),
                _fmt(row.get("NE")),
                _fmt(row.get("OSR")),
                _fmt(row.get("RuntimeX")),
                _fmt(row.get("BadFlipRate")),
                _fmt(row.get("FlipAcceptPct")),
            ]
        )
    out = Path(args.out or "results/table_sota_vln.tex")
    _write_table(headers, rows, "R2R performance of lightweight VLN agents.", "tab:sota_vln", out)


def _load_markdown_table(path: Path) -> tuple[list[str], list[list[str]]]:
    headers: list[str] = []
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set(cells) == {"---"} or set(cells) == {"-"}:
                continue
            if not headers:
                headers = cells
                continue
            rows.append(cells)
    return headers, rows


def cost_mode(args: argparse.Namespace) -> None:
    headers, md_rows = _load_markdown_table(Path("results/table_cost_r2r.md"))
    latex_rows = []
    for row in md_rows:
        latex_rows.append([row[0]] + [_fmt(value) for value in row[1:]])
    out = Path(args.out or "results/table_cost_r2r.tex")
    _write_table(headers, latex_rows, "Performance-risk-cost summary on R2R val-unseen.", "tab:cost_r2r", out)


def ablation_mode(args: argparse.Namespace) -> None:
    data = _load_json(Path("results/ablation_duet_modules.json"))
    columns = data["columns"]
    rows = []
    for row in data["rows"]:
        cells = [row["Method"]]
        for col in columns:
            cells.append(_fmt(row.get(col)))
        rows.append(cells)
    headers = ["Method"] + columns
    out = Path(args.out or "results/table_ablation_duet.tex")
    _write_table(headers, rows, "DUET module ablation on R2R val-unseen.", "tab:ablation_duet", out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit LaTeX tables for VLN results.")
    parser.add_argument(
        "--mode",
        choices=["sota", "cost", "ablation"],
        required=True,
    )
    parser.add_argument("--out", help="Optional output .tex path")
    args = parser.parse_args()
    if args.mode == "sota":
        sota_mode(args)
    elif args.mode == "cost":
        cost_mode(args)
    else:
        ablation_mode(args)


if __name__ == "__main__":
    main()

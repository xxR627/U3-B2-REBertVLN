#!/usr/bin/env python3
"""Shared helpers for building Markdown/JSON tables from VLN JSONL dumps."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from report_main import summarize_jsonl_file

DEFAULT_COLUMNS = ["SR", "SPL", "NE", "OSR", "RuntimeX", "BadFlipRate", "FlipAcceptPct", "Notes"]


def _load_conf(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    conf_path = Path(path)
    if not conf_path.exists():
        raise FileNotFoundError(f"Conformal JSON not found: {conf_path}")
    with conf_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric_from_summary(summary: Dict[str, Any], key: str) -> Optional[float]:
    mapping = {
        "SR": "final_sr",
        "ΔSR": "delta_sr",
        "SPL": "final_spl",
        "NE": "final_ne",
        "OSR": "final_osr",
        "RuntimeX": "runtime_median",
        "BadFlipRate": "bad_flip_rate",
        "FlipAcceptPct": "flip_accept_pct",
        "FlipAttemptPct": "flip_attempt_pct",
        "ConformalUsedPct": "conformal_used_pct",
    }
    source = mapping.get(key, key)
    value = summary.get(source)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_markdown_value(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


@dataclass
class TableEntry:
    name: str
    notes: str = ""
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)

    def to_row(self, columns: List[str]) -> List[str]:
        row = [self.name]
        for col in columns:
            if col == "Notes":
                row.append(self.notes or "")
                continue
            row.append(_format_markdown_value(self.metrics.get(col)))
        return row


@dataclass
class TableGroup:
    name: str
    title: str
    out_prefix: Path
    columns: List[str]
    rows: List[TableEntry]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.name,
            "title": self.title,
            "columns": ["Method"] + self.columns,
            "rows": [
                {"Method": entry.name, **entry.metrics, "Notes": entry.notes}
                for entry in self.rows
            ],
        }

    def write_outputs(self) -> None:
        self.out_prefix.parent.mkdir(parents=True, exist_ok=True)
        md_path = self.out_prefix.with_suffix(".md")
        json_path = self.out_prefix.with_suffix(".json")
        header = ["Method"] + self.columns

        with md_path.open("w", encoding="utf-8") as handle:
            handle.write("| " + " | ".join(header) + " |\n")
            handle.write("|" + "---|" * len(header) + "\n")
            for entry in self.rows:
                handle.write("| " + " | ".join(entry.to_row(self.columns)) + " |\n")

        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)


class TableBuilder:
    """Build tables from a JSON spec describing groups and entries."""

    def __init__(self, spec: Dict[str, Any], base_dir: Optional[Path] = None) -> None:
        self.spec = spec
        self.base_dir = base_dir or Path(".")

    def build(self, groups: Optional[List[str]] = None) -> List[TableGroup]:
        selected = []
        for name, cfg in self.spec.items():
            if groups and name not in groups:
                continue
            group = self._build_group(name, cfg)
            selected.append(group)
        if groups:
            missing = set(groups) - {g.name for g in selected}
            if missing:
                raise SystemExit(f"Groups not found in spec: {', '.join(sorted(missing))}")
        return selected

    def _build_group(self, name: str, cfg: Dict[str, Any]) -> TableGroup:
        title = cfg.get("title", name)
        out_prefix = Path(cfg.get("out", f"results/{name}_table"))
        columns = cfg.get("columns", DEFAULT_COLUMNS)
        if "Notes" not in columns:
            columns = columns + ["Notes"]
        rows: List[TableEntry] = []
        for entry_cfg in cfg.get("entries", []):
            entry = self._build_entry(entry_cfg, columns)
            rows.append(entry)
        return TableGroup(name=name, title=title, out_prefix=out_prefix, columns=columns, rows=rows)

    def _build_entry(self, cfg: Dict[str, Any], columns: List[str]) -> TableEntry:
        name = cfg["name"]
        notes = cfg.get("notes", "")
        entry_type = cfg.get("type", "dump")
        metrics: Dict[str, Optional[float]] = {}
        if entry_type == "manual":
            manual = cfg.get("metrics", {})
            for col in columns:
                if col == "Notes":
                    continue
                value = manual.get(col)
                metrics[col] = float(value) if isinstance(value, (int, float)) else None
        else:
            dump_path = self.base_dir / cfg["dump"]
            if not dump_path.exists():
                raise FileNotFoundError(f"Dump file not found: {dump_path}")
            conf_data = _load_conf(cfg.get("conf"))
            summary = summarize_jsonl_file(dump_path, conf_data)
            for col in columns:
                if col == "Notes":
                    continue
                metrics[col] = _metric_from_summary(summary, col)
        return TableEntry(name=name, notes=notes, metrics=metrics)

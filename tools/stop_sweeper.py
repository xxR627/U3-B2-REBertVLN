#!/usr/bin/env python3
"""Smart-stop hyperparameter sweeper (pure heuristic voting, no hard stops)."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RunSpec:
    name: str
    dataset: str
    cmd: List[str]
    csv_path: Path
    json_path: Path
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    spec: RunSpec
    success: bool
    sr: float = float("nan")
    spl: float = float("nan")
    heuristic_ratio: Optional[float] = None
    median_stop_distance: Optional[float] = None
    duration: Optional[float] = None
    error_msg: Optional[str] = None
    entries: int = 0


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smart-stop parameter sweeper")
    parser.add_argument("--infer", type=str, default="inference.py", help="Path to inference.py")
    parser.add_argument("--force", action="store_true", help="Re-run commands even if outputs exist")
    parser.add_argument("--max_workers", type=int, default=1, help="Concurrent workers for grid search")
    return parser.parse_args(argv)


def ensure_exists(path: Path) -> None:
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)


def command_exists(path: Path, *, force: bool) -> bool:
    return not force and path.exists()


def run_command(spec: RunSpec, *, force: bool) -> RunResult:
    csv_exists = command_exists(spec.csv_path, force=force)
    json_exists = command_exists(spec.json_path, force=force)
    if csv_exists and json_exists:
        return parse_outputs(spec, duration=None)

    ensure_exists(spec.csv_path)
    ensure_exists(spec.json_path)

    start = time.perf_counter()
    proc = subprocess.run(spec.cmd, cwd=spec.csv_path.parent.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    duration = time.perf_counter() - start

    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "ignore") or proc.stdout.decode("utf-8", "ignore")
        return RunResult(spec=spec, success=False, error_msg=msg.strip(), duration=duration)

    return parse_outputs(spec, duration=duration)


def parse_outputs(spec: RunSpec, duration: Optional[float]) -> RunResult:
    if not spec.json_path.exists():
        return RunResult(spec=spec, success=False, error_msg="missing JSONL output", duration=duration)

    try:
        entries = list(read_jsonl(spec.json_path))
    except Exception as exc:  # pragma: no cover - defensive
        return RunResult(spec=spec, success=False, error_msg=f"failed to read JSONL: {exc}", duration=duration)

    if not entries:
        return RunResult(spec=spec, success=False, error_msg="empty JSONL output", duration=duration)

    sr_vals = []
    spl_vals = []
    stop_distances = []
    heuristic_hits = 0

    for entry in entries:
        sr_vals.append(float(entry.get("SR", 0.0)))
        spl_vals.append(float(entry.get("SPL", 0.0)))
        stop_distances.append(float(entry.get("stop_distance", 0.0)))
        reason = str(entry.get("stop_reason", "") or "")
        if reason.startswith("heuristic:"):
            heuristic_hits += 1

    count = len(entries)
    sr = float(np.mean(sr_vals))
    spl = float(np.mean(spl_vals))
    heuristic_ratio = heuristic_hits / count if count else None
    median_stop = float(np.median(stop_distances)) if stop_distances else None

    return RunResult(
        spec=spec,
        success=True,
        sr=sr,
        spl=spl,
        heuristic_ratio=heuristic_ratio,
        median_stop_distance=median_stop,
        duration=duration,
        entries=count,
    )


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(str(cell)))

    header_line = " | ".join(str(headers[i]).ljust(widths[i]) for i in range(len(headers)))
    separator = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body_lines = [" | ".join(str(row[i]).ljust(widths[i]) for i in range(len(headers))) for row in rows]
    return "\n".join([header_line, separator] + body_lines)


def format_ratio(value: Optional[float], *, baseline: Optional[float]) -> str:
    if value is None or baseline in (None, 0):
        return "-"
    return f"{value / baseline:.2f}x"


def sanitize_value(val: float) -> str:
    return f"{int(round(val * 100)):02d}"


# ---------------------------------------------------------------------------
# Sweeper logic
# ---------------------------------------------------------------------------


def build_baseline_seen(infer_path: Path) -> RunSpec:
    csv_path = Path("results/baseline_seen.csv")
    json_path = Path("results/baseline_seen.jsonl")
    cmd = [
        "python",
        str(infer_path),
        "--mode",
        "beam",
        "--split",
        "val_seen",
        "--num_episodes",
        "200",
        "--seed",
        "0",
        "--beam_k",
        "5",
        "--alpha",
        "0.7",
        "--use_dedupe",
        "--use_zigzag",
        "--min_step_m",
        "0.6",
        "--log",
        str(json_path),
        "--output_csv",
        str(csv_path),
    ]
    return RunSpec("baseline", "val_seen", cmd, csv_path, json_path)


def build_baseline_unseen(infer_path: Path) -> RunSpec:
    csv_path = Path("results/baseline_unseen.csv")
    json_path = Path("results/baseline_unseen.jsonl")
    cmd = [
        "python",
        str(infer_path),
        "--mode",
        "beam",
        "--split",
        "val_unseen",
        "--num_episodes",
        "200",
        "--seed",
        "0",
        "--beam_k",
        "5",
        "--alpha",
        "0.7",
        "--use_dedupe",
        "--use_zigzag",
        "--min_step_m",
        "0.6",
        "--log",
        str(json_path),
        "--output_csv",
        str(csv_path),
    ]
    return RunSpec("baseline", "val_unseen", cmd, csv_path, json_path)


def build_seen_spec(
    infer_path: Path,
    p_stop: float,
    H_hi: float,
    d_min: float,
) -> RunSpec:
    label = f"p{sanitize_value(p_stop)}_h{sanitize_value(H_hi)}_d{sanitize_value(d_min)}"
    csv_path = Path(f"results/stop_sweeper_seen_{label}.csv")
    json_path = Path(f"results/stop_sweeper_seen_{label}.jsonl")
    cmd = [
        "python",
        str(infer_path),
        "--mode",
        "beam",
        "--split",
        "val_seen",
        "--num_episodes",
        "200",
        "--seed",
        "0",
        "--beam_k",
        "5",
        "--alpha",
        "0.7",
        "--use_dedupe",
        "--use_zigzag",
        "--min_step_m",
        "0.6",
        "--use_smartstop",
        "--majority_stop",
        "--need_heuristic_vote",
        "1",
        "--patience",
        "2",
        "--entropy_smooth",
        "1",
        "--soft_dist",
        "3.2",
        "--max_steps",
        "35",
        "--enter_thresh",
        "None",
        "--hard_thresh",
        "None",
        "--min_gain_on_cross",
        "0.0",
        "--disable_cross_stop",
        "1",
        "--disable_hard_stop",
        "1",
        "--near_relax",
        "0",
        "--p_stop",
        f"{p_stop:.2f}",
        "--H_hi",
        f"{H_hi:.2f}",
        "--d_min",
        f"{d_min:.2f}",
        "--log",
        str(json_path),
        "--output_csv",
        str(csv_path),
    ]
    params = {"p_stop": p_stop, "H_hi": H_hi, "d_min": d_min}
    return RunSpec(label, "val_seen", cmd, csv_path, json_path, params=params)


def build_unseen_spec(infer_path: Path, best: RunSpec) -> RunSpec:
    label = f"{best.name}_unseen"
    csv_path = Path(f"results/stop_sweeper_unseen_{best.name}.csv")
    json_path = Path(f"results/stop_sweeper_unseen_{best.name}.jsonl")
    cmd = [
        "python",
        str(infer_path),
        "--mode",
        "beam",
        "--split",
        "val_unseen",
        "--num_episodes",
        "200",
        "--seed",
        "0",
        "--beam_k",
        "5",
        "--alpha",
        "0.7",
        "--use_dedupe",
        "1",
        "--use_zigzag",
        "1",
        "--min_step_m",
        "0.6",
        "--use_smartstop",
        "1",
        "--majority_stop",
        "1",
        "--need_heuristic_vote",
        "1",
        "--patience",
        "2",
        "--entropy_smooth",
        "1",
        "--soft_dist",
        "3.2",
        "--max_steps",
        "35",
        "--enter_thresh",
        "None",
        "--hard_thresh",
        "None",
        "--min_gain_on_cross",
        "0.0",
        "--disable_cross_stop",
        "1",
        "--disable_hard_stop",
        "1",
        "--near_relax",
        "0",
        "--p_stop",
        f"{best.params['p_stop']:.2f}",
        "--H_hi",
        f"{best.params['H_hi']:.2f}",
        "--d_min",
        f"{best.params['d_min']:.2f}",
        "--log",
        str(json_path),
        "--output_csv",
        str(csv_path),
    ]
    return RunSpec(label, "val_unseen", cmd, csv_path, json_path, params=best.params.copy())


def collect_grid_specs(infer_path: Path) -> List[RunSpec]:
    p_stops = [0.22, 0.24, 0.26, 0.28]
    h_vals = [0.26, 0.28, 0.30, 0.32]
    d_vals = [0.02, 0.03, 0.04, 0.05]

    specs: List[RunSpec] = []
    for p_stop, h_hi, d_min in itertools.product(p_stops, h_vals, d_vals):
        specs.append(build_seen_spec(infer_path, p_stop, h_hi, d_min))
    return specs


def run_specs(
    specs: Sequence[RunSpec],
    *,
    force: bool,
    max_workers: int,
) -> Dict[str, RunResult]:
    results: Dict[str, RunResult] = {}
    if max_workers <= 1:
        for spec in specs:
            results[spec.name] = run_command(spec, force=force)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(run_command, spec, force=force): spec for spec in specs}
            for future in as_completed(future_map):
                spec = future_map[future]
                try:
                    results[spec.name] = future.result()
                except Exception as exc:  # pragma: no cover - defensive
                    results[spec.name] = RunResult(spec=spec, success=False, error_msg=str(exc))
    return results


def check_seen_pass(
    result: RunResult,
    baseline: RunResult,
) -> Tuple[bool, Dict[str, bool]]:
    deltas = {
        "A": result.sr >= baseline.sr + 0.02,
        "B": result.spl >= baseline.spl - 0.01,
        "C": result.heuristic_ratio is not None and 0.20 <= result.heuristic_ratio <= 0.50,
        "D": result.median_stop_distance is not None and result.median_stop_distance <= 3.5,
    }
    return all(deltas.values()), deltas


def check_unseen_pass(result: RunResult, baseline: RunResult) -> Tuple[bool, Dict[str, bool]]:
    deltas = {
        "U1": result.sr >= baseline.sr + 0.01,
        "U2": result.spl >= baseline.spl - 0.01,
        "U3": result.median_stop_distance is not None and result.median_stop_distance <= 3.5,
    }
    return all(deltas.values()), deltas


def format_seen_row(
    result: RunResult,
    baseline: RunResult,
    deltas: Dict[str, bool],
    duration_baseline: Optional[float],
    passed: bool,
) -> List[str]:
    spec = result.spec
    params = spec.params
    delta_sr = result.sr - baseline.sr
    delta_spl = result.spl - baseline.spl
    heur = (
        f"{result.heuristic_ratio * 100:.1f}"
        if result.heuristic_ratio is not None
        else "-"
    )
    median = (
        f"{result.median_stop_distance:.2f}"
        if result.median_stop_distance is not None
        else "-"
    )
    duration_ratio = format_ratio(result.duration, baseline=duration_baseline)
    indicator = "*" if passed else " "
    status = "PASS" if passed else ("ERROR" if not result.success else "FAIL")

    return [
        f"{indicator}{spec.name}",
        f"{params['p_stop']:.2f}",
        f"{params['H_hi']:.2f}",
        f"{params['d_min']:.2f}",
        f"{result.sr:.3f}",
        f"{delta_sr:+.3f}",
        f"{result.spl:.3f}",
        f"{delta_spl:+.3f}",
        heur,
        median,
        duration_ratio,
        status,
    ]


def format_unseen_row(
    result: RunResult,
    baseline: RunResult,
    deltas: Dict[str, bool],
    duration_baseline: Optional[float],
    passed: bool,
) -> List[str]:
    delta_sr = result.sr - baseline.sr
    delta_spl = result.spl - baseline.spl
    heur = (
        f"{result.heuristic_ratio * 100:.1f}"
        if result.heuristic_ratio is not None
        else "-"
    )
    median = (
        f"{result.median_stop_distance:.2f}"
        if result.median_stop_distance is not None
        else "-"
    )
    duration_ratio = format_ratio(result.duration, baseline=duration_baseline)
    indicator = "*" if passed else " "
    status = "PASS" if passed else ("ERROR" if not result.success else "FAIL")
    params = result.spec.params
    return [
        f"{indicator}{result.spec.name}",
        f"{params.get('p_stop', '-'):.2f}",
        f"{params.get('H_hi', '-'):.2f}",
        f"{params.get('d_min', '-'):.2f}",
        f"{result.sr:.3f}",
        f"{delta_sr:+.3f}",
        f"{result.spl:.3f}",
        f"{delta_spl:+.3f}",
        heur,
        median,
        duration_ratio,
        status,
    ]


def write_summary(rows: List[Dict[str, Any]]) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(f"results/stop_sweeper_summary_{timestamp}.csv")
    ensure_exists(path)
    fieldnames = [
        "dataset",
        "config",
        "p_stop",
        "H_hi",
        "d_min",
        "sr",
        "spl",
        "delta_sr",
        "delta_spl",
        "heuristic_ratio",
        "median_stop_distance",
        "duration",
        "status",
        "info",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[summary] wrote {path}")


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    infer_path = Path(args.infer).resolve()
    if not infer_path.exists():
        print(f"[error] inference script not found: {infer_path}", file=sys.stderr)
        sys.exit(1)

    baseline_seen_spec = build_baseline_seen(infer_path)
    baseline_seen = run_command(baseline_seen_spec, force=args.force)
    if not baseline_seen.success:
        print("[error] baseline seen failed:", baseline_seen.error_msg, file=sys.stderr)
        sys.exit(1)

    grid_specs = collect_grid_specs(infer_path)
    seen_results = run_specs(grid_specs, force=args.force, max_workers=args.max_workers)

    # Evaluate seen runs
    summary_rows: List[Dict[str, Any]] = []
    pass_candidates: List[Tuple[float, float, RunResult]] = []
    table_rows: List[List[str]] = []

    baseline_duration = baseline_seen.duration

    for spec in grid_specs:
        result = seen_results[spec.name]
        passed, deltas = check_seen_pass(result, baseline_seen)
        entry = format_seen_row(result, baseline_seen, deltas, baseline_duration, passed)
        table_rows.append(entry)

        summary_rows.append(
            {
                "dataset": result.spec.dataset,
                "config": result.spec.name,
                "p_stop": result.spec.params["p_stop"],
                "H_hi": result.spec.params["H_hi"],
                "d_min": result.spec.params["d_min"],
                "sr": result.sr,
                "spl": result.spl,
                "delta_sr": result.sr - baseline_seen.sr,
                "delta_spl": result.spl - baseline_seen.spl,
                "heuristic_ratio": result.heuristic_ratio,
                "median_stop_distance": result.median_stop_distance,
                "duration": result.duration,
                "status": "PASS" if passed else ("ERROR" if not result.success else "FAIL"),
                "info": json.dumps(deltas, sort_keys=True),
            }
        )

        if passed:
            pass_candidates.append((result.sr, result.spl, result))

    table_rows.sort(key=lambda row: float(row[4]), reverse=True)

    print("=== val_seen ===")
    headers = [
        "config",
        "p_stop",
        "H_hi",
        "d_min",
        "SR",
        "ΔSR",
        "SPL",
        "ΔSPL",
        "heur%",
        "median_stop",
        "time",
        "status",
    ]
    print(format_table(headers, table_rows))

    summary_rows.insert(
        0,
        {
            "dataset": baseline_seen.spec.dataset,
            "config": "baseline",
            "p_stop": "",
            "H_hi": "",
            "d_min": "",
            "sr": baseline_seen.sr,
            "spl": baseline_seen.spl,
            "delta_sr": 0.0,
            "delta_spl": 0.0,
            "heuristic_ratio": baseline_seen.heuristic_ratio,
            "median_stop_distance": baseline_seen.median_stop_distance,
            "duration": baseline_seen.duration,
            "status": "BASELINE",
            "info": "",
        },
    )

    if not pass_candidates:
        write_summary(summary_rows)
        print("RESULT: FAIL_SEEN  next: retune_stop")
        return

    # Choose best seen configuration (highest SR, tie-break by SPL)
    pass_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_seen_result = pass_candidates[0][2]
    best_seen_spec = best_seen_result.spec

    # Run unseen baseline and best seen on unseen
    baseline_unseen_spec = build_baseline_unseen(infer_path)
    baseline_unseen = run_command(baseline_unseen_spec, force=args.force)
    if not baseline_unseen.success:
        write_summary(summary_rows)
        print("[error] baseline unseen failed:", baseline_unseen.error_msg, file=sys.stderr)
        print("RESULT: FAIL_UNSEEN  next: retune_stop")
        return

    best_unseen_spec = build_unseen_spec(infer_path, best_seen_spec)
    best_unseen = run_command(best_unseen_spec, force=args.force)

    passed_unseen, unseen_deltas = check_unseen_pass(best_unseen, baseline_unseen)

    # Prepare unseen table
    unseen_rows = []
    baseline_unseen_row = [
        " baseline",
        "-",
        "-",
        "-",
        f"{baseline_unseen.sr:.3f}",
        "+0.000",
        f"{baseline_unseen.spl:.3f}",
        "+0.000",
        "-",
        f"{baseline_unseen.median_stop_distance:.2f}" if baseline_unseen.median_stop_distance else "-",
        "-",
        "BASELINE",
    ]
    unseen_rows.append(baseline_unseen_row)
    unseen_rows.append(
        format_unseen_row(
            best_unseen,
            baseline_unseen,
            unseen_deltas,
            baseline_unseen.duration,
            passed_unseen,
        )
    )

    print("=== val_unseen ===")
    print(format_table(headers, unseen_rows))

    summary_rows.extend(
        [
            {
                "dataset": baseline_unseen.spec.dataset,
                "config": "baseline",
                "p_stop": "",
                "H_hi": "",
                "d_min": "",
                "sr": baseline_unseen.sr,
                "spl": baseline_unseen.spl,
                "delta_sr": 0.0,
                "delta_spl": 0.0,
                "heuristic_ratio": baseline_unseen.heuristic_ratio,
                "median_stop_distance": baseline_unseen.median_stop_distance,
                "duration": baseline_unseen.duration,
                "status": "BASELINE",
                "info": "",
            },
            {
                "dataset": best_unseen.spec.dataset,
                "config": best_unseen.spec.name,
                "p_stop": best_unseen.spec.params["p_stop"],
                "H_hi": best_unseen.spec.params["H_hi"],
                "d_min": best_unseen.spec.params["d_min"],
                "sr": best_unseen.sr,
                "spl": best_unseen.spl,
                "delta_sr": best_unseen.sr - baseline_unseen.sr,
                "delta_spl": best_unseen.spl - baseline_unseen.spl,
                "heuristic_ratio": best_unseen.heuristic_ratio,
                "median_stop_distance": best_unseen.median_stop_distance,
                "duration": best_unseen.duration,
                "status": "PASS" if passed_unseen else ("ERROR" if not best_unseen.success else "FAIL"),
                "info": json.dumps(unseen_deltas, sort_keys=True),
            },
        ]
    )

    write_summary(summary_rows)

    if passed_unseen:
        print("RESULT: PASS  next: proceed_to_uncertainty")
    else:
        print("RESULT: FAIL_UNSEEN  next: retune_stop")


if __name__ == "__main__":
    main()

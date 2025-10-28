#!/usr/bin/env python3
"""Utility for tuning smart-stop thresholds across seen/unseen splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RunConfig:
    name: str
    dataset: str
    csv_path: Path
    json_path: Path
    cmd: List[str]
    thresholds: Dict[str, float] = field(default_factory=dict)


@dataclass
class RunResult:
    name: str
    dataset: str
    sr: float
    spl: float
    heuristic_ratio: Optional[float]
    distance_hard_ratio: Optional[float]
    distance_cross_ratio: Optional[float]
    median_stop_distance: Optional[float]
    csv_path: Path
    json_path: Path
    thresholds: Dict[str, float] = field(default_factory=dict)
    delta_sr: float = 0.0
    delta_spl: float = 0.0
    flags: str = ""


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate smart-stop threshold grids.")
    parser.add_argument(
        "--infer",
        type=str,
        default=None,
        help="Path to inference.py (defaults to repo root inference.py).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run inference even if cached CSV/JSONL outputs exist.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Collect per-step entropy/progress statistics on val_seen and exit.",
    )
    parser.add_argument(
        "--ne_parity_check",
        action="store_true",
        help="Run val_seen parity check between logged dist_success and evaluator NE.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    infer_path = Path(args.infer).resolve() if args.infer else repo_root / "inference.py"
    if not infer_path.exists():
        print(f"[error] inference script not found: {infer_path}", file=sys.stderr)
        print("RESULT: ERROR")
        sys.exit(1)

    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.probe:
        run_probe(infer_path, results_dir, repo_root, force=args.force)
        return
    if args.ne_parity_check:
        run_ne_parity(infer_path, results_dir, repo_root, force=args.force)
        return

    seen_runs = build_seen_configs(infer_path, results_dir)
    unseen_runs = build_unseen_configs(infer_path, results_dir)

    summary_rows: List[Dict[str, Any]] = []
    table_sections: Dict[str, List[List[str]]] = {"val_seen": [], "val_unseen": []}

    seen_baseline = execute_run(seen_runs["baseline"], repo_root, force=args.force)
    seen_baseline.flags = "baseline"
    summary_rows.append(summary_row(seen_baseline))
    table_sections["val_seen"].append(format_row(seen_baseline))

    for cfg in seen_runs.get("deprecated", []):
        cached = load_cached_result(cfg)
        if cached is None:
            continue
        print(f"[deprecated-cache] {cfg.dataset}:{cfg.name}")
        cached.delta_sr = cached.sr - seen_baseline.sr
        cached.delta_spl = cached.spl - seen_baseline.spl
        cached.flags = "deprecated"
        summary_rows.append(summary_row(cached))
        table_sections["val_seen"].append(format_row(cached))

    pass_candidates: List[RunResult] = []
    for cfg in seen_runs["grids"]:
        result = execute_run(cfg, repo_root, force=args.force)
        result.delta_sr = result.sr - seen_baseline.sr
        result.delta_spl = result.spl - seen_baseline.spl

        cond_a = (
            result.sr >= seen_baseline.sr + 0.02
            and result.spl >= seen_baseline.spl - 0.01
        )
        cond_b = result.heuristic_ratio is not None and 0.20 <= result.heuristic_ratio <= 0.50
        cond_c = result.median_stop_distance is not None and result.median_stop_distance <= 3.5

        flags: List[str] = []
        if cond_a:
            flags.append("A")
        if cond_b:
            flags.append("B")
        if cond_c:
            flags.append("C")
        result.flags = "+".join(flags) if flags else "-"

        if cond_a and cond_b and cond_c:
            pass_candidates.append(result)

        summary_rows.append(summary_row(result))
        table_sections["val_seen"].append(format_row(result))

    if not pass_candidates:
        print("=== val_seen ===")
        print(
            format_table(
                [
                    "dataset",
                    "config",
                    "SR",
                    "ΔSR",
                    "SPL",
                    "ΔSPL",
                    "heur%",
                    "hard%",
                    "cross%",
                    "median_stop",
                    "flags",
                ],
                table_sections["val_seen"],
            )
        )
        print("=== val_unseen ===")
        print("(skipped: PASS_SEEN not met)")
        write_summary(results_dir, summary_rows)
        print("RESULT: FAIL_SEEN  next: retune_stop")
        print("Hint: try --enter_thresh 3.1, lower --p_stop/--H_hi, raise --d_min, or relax --min_gain_on_cross.")
        return

    best_seen = select_best_candidate(pass_candidates)

    baseline_unseen = execute_run(unseen_runs["baseline"], repo_root, force=args.force)
    baseline_unseen.flags = "baseline"
    summary_rows.append(summary_row(baseline_unseen))
    table_sections["val_unseen"].append(format_row(baseline_unseen))

    best_unseen_cfg = build_best_unseen_config(best_seen, unseen_runs["template"])
    best_unseen = execute_run(best_unseen_cfg, repo_root, force=args.force)
    best_unseen.delta_sr = best_unseen.sr - baseline_unseen.sr
    best_unseen.delta_spl = best_unseen.spl - baseline_unseen.spl
    cond_u = (
        best_unseen.sr >= baseline_unseen.sr + 0.01
        and best_unseen.spl >= baseline_unseen.spl - 0.01
        and best_unseen.median_stop_distance is not None
        and best_unseen.median_stop_distance <= 3.5
    )
    best_unseen.flags = "U" if cond_u else "-"
    summary_rows.append(summary_row(best_unseen))
    table_sections["val_unseen"].append(format_row(best_unseen))

    write_summary(results_dir, summary_rows)

    print("=== val_seen ===")
    print(
        format_table(
            [
                "dataset",
                "config",
                "SR",
                "ΔSR",
                "SPL",
                "ΔSPL",
                "heur%",
                "hard%",
                "cross%",
                "median_stop",
                "flags",
            ],
            table_sections["val_seen"],
        )
    )
    print("=== val_unseen ===")
    print(
        format_table(
            [
                "dataset",
                "config",
                "SR",
                "ΔSR",
                "SPL",
                "ΔSPL",
                "heur%",
                "hard%",
                "cross%",
                "median_stop",
                "flags",
            ],
            table_sections["val_unseen"],
        )
    )

    if cond_u:
        print("RESULT: PASS  next: proceed_to_uncertainty")
    else:
        print("RESULT: FAIL_UNSEEN  next: retune_stop")


def build_seen_configs(infer_path: Path, results_dir: Path) -> Dict[str, Any]:
    baseline_cfg = RunConfig(
        name="baseline",
        dataset="val_seen",
        csv_path=results_dir / "baseline_seen.csv",
        json_path=results_dir / "baseline_seen.jsonl",
        cmd=[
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
            str(results_dir / "baseline_seen.jsonl"),
            "--output_csv",
            str(results_dir / "baseline_seen.csv"),
            "--enter_thresh",
            "3.0",
            "--hard_thresh",
            "2.8",
            "--min_gain_on_cross",
            "0.2",
        ],
    )

    deprecated: List[RunConfig] = []
    deprecated_params = [
        ("D", 0.35, 1.0, 0.02),
        ("E", 0.32, 0.9, 0.02),
        ("F", 0.34, 1.0, 0.03),
    ]
    for label, p_stop, H_hi, d_min in deprecated_params:
        deprecated.append(
            RunConfig(
                name=f"grid_{label}",
                dataset="val_seen",
                csv_path=results_dir / f"stop_{label}_seen.csv",
                json_path=results_dir / f"stop_{label}_seen.jsonl",
                cmd=[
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
                    "--patience",
                    "2",
                    "--entropy_smooth",
                    "--soft_dist",
                    "3.2",
                    "--enter_thresh",
                    "3.0",
                    "--hard_thresh",
                    "2.8",
                    "--min_gain_on_cross",
                    "0.2",
                    "--p_stop",
                    f"{p_stop}",
                    "--H_hi",
                    f"{H_hi}",
                    "--d_min",
                    f"{d_min}",
                    "--max_steps",
                    "35",
                    "--log",
                    str(results_dir / f"stop_{label}_seen.jsonl"),
                    "--output_csv",
                    str(results_dir / f"stop_{label}_seen.csv"),
                ],
                thresholds={"p_stop": p_stop, "H_hi": H_hi, "d_min": d_min},
            )
        )

    grids: List[RunConfig] = []
    grid_params_new = [
        ("D2", 0.35, 1.0, 0.02),
        ("E2", 0.32, 0.9, 0.02),
        ("F2", 0.34, 1.0, 0.03),
    ]
    for label, p_stop, H_hi, d_min in grid_params_new:
        grids.append(
            RunConfig(
                name=f"grid_{label}",
                dataset="val_seen",
                csv_path=results_dir / f"stop_{label}_seen.csv",
                json_path=results_dir / f"stop_{label}_seen.jsonl",
                cmd=[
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
                    "--soft_dist",
                    "3.2",
                    "--enter_thresh",
                    "3.0",
                    "--hard_thresh",
                    "2.8",
                    "--min_gain_on_cross",
                    "0.2",
                    "--p_stop",
                    f"{p_stop}",
                    "--H_hi",
                    f"{H_hi}",
                    "--d_min",
                    f"{d_min}",
                    "--max_steps",
                    "35",
                    "--log",
                    str(results_dir / f"stop_{label}_seen.jsonl"),
                    "--output_csv",
                    str(results_dir / f"stop_{label}_seen.csv"),
                ],
                thresholds={"p_stop": p_stop, "H_hi": H_hi, "d_min": d_min},
            )
        )

    return {"baseline": baseline_cfg, "grids": grids, "deprecated": deprecated}


def build_unseen_configs(infer_path: Path, results_dir: Path) -> Dict[str, Any]:
    baseline_cfg = RunConfig(
        name="baseline",
        dataset="val_unseen",
        csv_path=results_dir / "baseline_unseen.csv",
        json_path=results_dir / "baseline_unseen.jsonl",
        cmd=[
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
            str(results_dir / "baseline_unseen.jsonl"),
            "--output_csv",
            str(results_dir / "baseline_unseen.csv"),
            "--enter_thresh",
            "3.0",
            "--hard_thresh",
            "2.8",
            "--min_gain_on_cross",
            "0.2",
        ],
    )

    template_cfg = RunConfig(
        name="best",
        dataset="val_unseen",
        csv_path=results_dir / "stop_best_unseen.csv",
        json_path=results_dir / "stop_best_unseen.jsonl",
        cmd=[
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
            "--use_smartstop",
            "--majority_stop",
            "--need_heuristic_vote",
            "1",
            "--patience",
            "2",
            "--entropy_smooth",
            "--soft_dist",
            "3.2",
            "--enter_thresh",
            "3.0",
            "--hard_thresh",
            "2.8",
            "--min_gain_on_cross",
            "0.2",
            "--p_stop",
            "0.0",
            "--H_hi",
            "0.0",
            "--d_min",
            "0.0",
            "--max_steps",
            "35",
            "--log",
            str(results_dir / "stop_best_unseen.jsonl"),
            "--output_csv",
            str(results_dir / "stop_best_unseen.csv"),
            "--force_stop_within",
            "3.0",
        ],
    )

    return {"baseline": baseline_cfg, "template": template_cfg}


def build_best_unseen_config(best_seen: RunResult, template: RunConfig) -> RunConfig:
    thresholds = best_seen.thresholds
    if not thresholds:
        raise ValueError("No thresholds found for best seen result.")

    cmd = list(template.cmd)
    for idx, token in enumerate(cmd):
        if token == "--p_stop":
            cmd[idx + 1] = f"{thresholds['p_stop']}"
        if token == "--H_hi":
            cmd[idx + 1] = f"{thresholds['H_hi']}"
        if token == "--d_min":
            cmd[idx + 1] = f"{thresholds['d_min']}"

    return RunConfig(
        name="best",
        dataset=template.dataset,
        csv_path=template.csv_path,
        json_path=template.json_path,
        cmd=cmd,
        thresholds=thresholds,
    )


def execute_run(config: RunConfig, cwd: Path, *, force: bool) -> RunResult:
    csv_exists = config.csv_path.exists()
    json_exists = config.json_path.exists()
    if force or not (csv_exists and json_exists):
        print(f"[run] {config.dataset}:{config.name}")
        proc = subprocess.run(config.cmd, cwd=str(cwd))
        if proc.returncode != 0:
            print(
                f"[error] command failed ({config.dataset}:{config.name})",
                file=sys.stderr,
            )
            print("RESULT: ERROR")
            sys.exit(1)
    else:
        print(f"[cache] {config.dataset}:{config.name}")

    if not config.json_path.exists() and not config.csv_path.exists():
        print(
            f"[error] missing outputs for {config.dataset}:{config.name}",
            file=sys.stderr,
        )
        print("RESULT: ERROR")
        sys.exit(1)

    entries = load_entries(config.csv_path, config.json_path)
    result = aggregate_entries(entries, config)
    return result


def load_entries(csv_path: Path, json_path: Path) -> List[Dict[str, Any]]:
    if json_path.exists():
        return list(read_jsonl(json_path))
    if csv_path.exists():
        return list(read_csv(csv_path))
    raise FileNotFoundError(f"No output files found for {csv_path}")


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def read_csv(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def aggregate_entries(entries: Sequence[Dict[str, Any]], config: RunConfig) -> RunResult:
    sr_vals: List[float] = []
    spl_vals: List[float] = []
    stop_distances: List[float] = []
    heuristic_hits = 0
    hard_hits = 0
    cross_hits = 0

    for entry in entries:
        sr_vals.append(safe_float(entry.get("SR", entry.get("sr", 0.0))))
        spl_vals.append(safe_float(entry.get("SPL", entry.get("spl", 0.0))))

        reason = str(entry.get("stop_reason", "") or "")
        if reason.startswith("heuristic:"):
            heuristic_hits += 1
        elif reason == "distance:hard":
            hard_hits += 1
        elif reason == "distance:cross":
            cross_hits += 1

        dist_val = safe_float(entry.get("stop_distance"))
        if math.isfinite(dist_val):
            stop_distances.append(dist_val)

    count = len(sr_vals)
    sr_mean = sum(sr_vals) / count if count else 0.0
    spl_mean = sum(spl_vals) / count if count else 0.0
    heuristic_ratio = heuristic_hits / count if count else None
    hard_ratio = hard_hits / count if count else None
    cross_ratio = cross_hits / count if count else None
    median_stop = statistics.median(stop_distances) if stop_distances else None

    return RunResult(
        name=config.name,
        dataset=config.dataset,
        sr=sr_mean,
        spl=spl_mean,
        heuristic_ratio=heuristic_ratio,
        distance_hard_ratio=hard_ratio,
        distance_cross_ratio=cross_ratio,
        median_stop_distance=median_stop,
        csv_path=config.csv_path,
        json_path=config.json_path,
        thresholds=dict(config.thresholds),
    )


def load_cached_result(config: RunConfig) -> Optional[RunResult]:
    if not (config.csv_path.exists() or config.json_path.exists()):
        return None
    entries = load_entries(config.csv_path, config.json_path)
    return aggregate_entries(entries, config)


def run_probe(infer_path: Path, results_dir: Path, repo_root: Path, *, force: bool) -> None:
    probe_cfg = RunConfig(
        name="probe",
        dataset="val_seen",
        csv_path=results_dir / "stop_probe.csv",
        json_path=results_dir / "stop_probe.jsonl",
        cmd=[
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
            "--soft_dist",
            "3.2",
            "--enter_thresh",
            "3.0",
            "--hard_thresh",
            "2.8",
            "--min_gain_on_cross",
            "0.2",
            "--p_stop",
            "0.34",
            "--H_hi",
            "1.0",
            "--d_min",
            "0.03",
            "--max_steps",
            "35",
            "--log",
            str(results_dir / "stop_probe.jsonl"),
            "--output_csv",
            str(results_dir / "stop_probe.csv"),
        ],
        thresholds={"p_stop": 0.34, "H_hi": 1.0, "d_min": 0.03},
    )

    execute_run(probe_cfg, repo_root, force=force)

    if not probe_cfg.json_path.exists():
        print(f"[error] probe JSONL not found: {probe_cfg.json_path}", file=sys.stderr)
        print("RESULT: ERROR")
        sys.exit(1)

    stats = compute_probe_stats(probe_cfg.json_path)
    stats["command"] = probe_cfg.cmd

    print("=== probe percentiles (val_seen, 200 episodes) ===")
    print(format_percentile_line("H_raw", stats["entropy_raw"]))
    print(format_percentile_line("H_smooth", stats["entropy_smooth"]))
    delta_info = stats["delta"]
    print(format_percentile_line(delta_info["name"], delta_info["stats"]))

    output_path = results_dir / "stop_probe_stats.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    print(f"[probe] wrote {output_path}")


def run_ne_parity(infer_path: Path, results_dir: Path, repo_root: Path, *, force: bool) -> None:
    parity_cfg = RunConfig(
        name="ne_parity",
        dataset="val_seen",
        csv_path=results_dir / "stop_ne_parity.csv",
        json_path=results_dir / "stop_ne_parity.jsonl",
        cmd=[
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
            "--soft_dist",
            "3.2",
            "--enter_thresh",
            "3.0",
            "--hard_thresh",
            "2.8",
            "--min_gain_on_cross",
            "0.2",
            "--p_stop",
            "0.28",
            "--H_hi",
            "0.35",
            "--d_min",
            "0.02",
            "--max_steps",
            "35",
            "--log",
            str(results_dir / "stop_ne_parity.jsonl"),
            "--output_csv",
            str(results_dir / "stop_ne_parity.csv"),
        ],
        thresholds={"p_stop": 0.28, "H_hi": 0.35, "d_min": 0.02},
    )

    execute_run(parity_cfg, repo_root, force=force)

    entries = list(read_jsonl(parity_cfg.json_path))
    diffs: List[float] = []
    for entry in entries:
        dist_success = safe_float(entry.get("dist_success", entry.get("stop_distance", math.nan)))
        ne_eval = safe_float(entry.get("NE", entry.get("nav_error", math.nan)))
        if math.isfinite(dist_success) and math.isfinite(ne_eval):
            diffs.append(abs(dist_success - ne_eval))

    count = len(diffs)
    if diffs:
        diffs_array = np.asarray(diffs, dtype=np.float64)
        mean_diff = float(np.mean(diffs_array))
        median_diff = float(np.median(diffs_array))
        p95_diff = float(np.percentile(diffs_array, 95))
        ratio_gt = float(np.mean(diffs_array > 0.2))
    else:
        mean_diff = median_diff = p95_diff = ratio_gt = 0.0

    print("=== ne parity (val_seen, 200 episodes) ===")
    print(
        f"|diff| mean={mean_diff:.4f} median={median_diff:.4f} "
        f"p95={p95_diff:.4f} gt0.2={ratio_gt*100:.2f}% (n={count})"
    )

    output = {
        "generated_at": datetime.now().isoformat(),
        "episodes": count,
        "mean_abs_diff": mean_diff,
        "median_abs_diff": median_diff,
        "p95_abs_diff": p95_diff,
        "ratio_gt_0.2": ratio_gt,
        "command": parity_cfg.cmd,
    }

    output_path = results_dir / "ne_parity_seen.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    print(f"[ne-parity] wrote {output_path}")

def compute_probe_stats(json_path: Path) -> Dict[str, Any]:
    entries = list(read_jsonl(json_path))
    entropy_raw: List[float] = []
    entropy_smooth: List[float] = []
    progress_vals: List[float] = []
    distance_vals: List[float] = []

    for entry in entries:
        entropy_raw.extend(_extract_series(entry.get("entropy_series")))
        smooth_series = entry.get("entropy_smooth_series")
        if not smooth_series:
            smooth_series = entry.get("entropy_series")
        entropy_smooth.extend(_extract_series(smooth_series))
        progress_vals.extend(_extract_series(entry.get("progress_delta_series")))
        distance_vals.extend(_extract_series(entry.get("distance_delta_series")))

    percentiles = [10, 25, 50, 75, 90]
    raw_stats = percentile_summary(entropy_raw, percentiles)
    smooth_stats = percentile_summary(entropy_smooth, percentiles)

    if progress_vals:
        delta_name = "progress_delta"
        delta_stats = percentile_summary(progress_vals, percentiles)
    else:
        delta_name = "distance_delta"
        delta_stats = percentile_summary(distance_vals, percentiles)

    return {
        "generated_at": datetime.now().isoformat(),
        "episodes": len(entries),
        "entropy_raw": raw_stats,
        "entropy_smooth": smooth_stats,
        "delta": {"name": delta_name, "stats": delta_stats},
    }


def _extract_series(values: Any) -> List[float]:
    result: List[float] = []
    if isinstance(values, (list, tuple)):
        for item in values:
            try:
                val = float(item)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                result.append(val)
    return result


def percentile_summary(values: Sequence[float], percentiles: Sequence[int]) -> Dict[str, Any]:
    stats: Dict[str, Any] = {"count": len(values)}
    for p in percentiles:
        stats[f"p{p}"] = None
    if not values:
        return stats
    array = np.asarray(values, dtype=np.float64)
    quantiles = np.percentile(array, percentiles)
    for idx, p in enumerate(percentiles):
        stats[f"p{p}"] = float(quantiles[idx])
    return stats


def format_percentile_line(label: str, stats: Dict[str, Any]) -> str:
    keys = ["p10", "p25", "p50", "p75", "p90"]
    parts = []
    for key in keys:
        val = stats.get(key)
        if val is None:
            parts.append(f"{key}=nan")
        else:
            parts.append(f"{key}={val:.3f}")
    count = stats.get("count", 0)
    return f"{label:<12} " + " ".join(parts) + f" | n={count}"


def safe_float(value: Any) -> float:
    try:
        if value is None or value == "":
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def select_best_candidate(candidates: Sequence[RunResult]) -> RunResult:
    def candidate_key(result: RunResult) -> Tuple[float, float]:
        heur = result.heuristic_ratio if result.heuristic_ratio is not None else 0.0
        return (
            result.sr,
            -abs(0.35 - heur),
        )

    return max(candidates, key=candidate_key)


def format_row(result: RunResult) -> List[str]:
    heur = (
        f"{result.heuristic_ratio * 100:.1f}"
        if result.heuristic_ratio is not None
        else "-"
    )
    hard = (
        f"{result.distance_hard_ratio * 100:.1f}"
        if result.distance_hard_ratio is not None
        else "-"
    )
    cross = (
        f"{result.distance_cross_ratio * 100:.1f}"
        if result.distance_cross_ratio is not None
        else "-"
    )
    median = (
        f"{result.median_stop_distance:.2f}"
        if result.median_stop_distance is not None
        else "-"
    )
    delta_sr = f"{result.delta_sr:+.3f}"
    delta_spl = f"{result.delta_spl:+.3f}"
    return [
        result.dataset,
        result.name,
        f"{result.sr:.3f}",
        delta_sr,
        f"{result.spl:.3f}",
        delta_spl,
        heur,
        hard,
        cross,
        median,
        result.flags or "-",
    ]


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    header_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    separator = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body_lines = [" | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) for row in rows]
    return "\n".join([header_line, separator] + body_lines)


def summary_row(result: RunResult) -> Dict[str, Any]:
    return {
        "dataset": result.dataset,
        "config": result.name,
        "sr": f"{result.sr:.5f}",
        "spl": f"{result.spl:.5f}",
        "heuristic_ratio": ""
        if result.heuristic_ratio is None
        else f"{result.heuristic_ratio:.5f}",
        "distance_hard_ratio": ""
        if result.distance_hard_ratio is None
        else f"{result.distance_hard_ratio:.5f}",
        "distance_cross_ratio": ""
        if result.distance_cross_ratio is None
        else f"{result.distance_cross_ratio:.5f}",
        "median_stop_distance": ""
        if result.median_stop_distance is None
        else f"{result.median_stop_distance:.5f}",
        "delta_sr": f"{result.delta_sr:.5f}",
        "delta_spl": f"{result.delta_spl:.5f}",
        "flags": result.flags or "",
        "csv_path": str(result.csv_path),
        "json_path": str(result.json_path),
        "p_stop": result.thresholds.get("p_stop", ""),
        "H_hi": result.thresholds.get("H_hi", ""),
        "d_min": result.thresholds.get("d_min", ""),
    }


def write_summary(results_dir: Path, rows: Sequence[Dict[str, Any]]) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"stop_tuner_summary_{timestamp}.csv"
    fieldnames = [
        "dataset",
        "config",
        "sr",
        "spl",
        "heuristic_ratio",
        "distance_hard_ratio",
        "distance_cross_ratio",
        "median_stop_distance",
        "delta_sr",
        "delta_spl",
        "flags",
        "csv_path",
        "json_path",
        "p_stop",
        "H_hi",
        "d_min",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[summary] wrote {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Uncertainty sweep runner for VLN inference."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _to_bool(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return None


def add_flag(argv: List[str], name: str, value: Any) -> None:
    vb = _to_bool(value)
    if vb is True:
        argv.append(name)


def add_kv(argv: List[str], name: str, value: Any) -> None:
    if value is not None:
        argv.extend([name, str(value)])


@dataclass
class RunConfig:
    name: str
    dataset: str
    cmd: List[str]
    csv_path: Path
    json_path: Path
    flags: Dict[str, Any]


@dataclass
class RunResult:
    config: RunConfig
    success: bool
    sr: float = float("nan")
    spl: float = float("nan")
    ne: float = float("nan")
    osr: float = float("nan")
    trigger_ratio: Optional[float] = None
    probe_time_ms: Optional[float] = None
    time_ratio: Optional[float] = None
    entries: int = 0
    error: Optional[str] = None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uncertainty sweep runner")
    parser.add_argument("--infer", type=str, default="inference.py")
    parser.add_argument("--p_stop", type=float, default=None)
    parser.add_argument("--H_hi", type=float, default=None)
    parser.add_argument("--d_min", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--wide", action="store_true")
    return parser.parse_args(argv)


def ensure_path(path: Path) -> None:
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)


def load_best_from_csv() -> Tuple[float, float, float]:
    candidates = list(Path("results").glob("stop_eval_seen*.csv"))
    if not candidates:
        return 0.26, 0.30, 0.03
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    with latest.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        return 0.26, 0.30, 0.03
    sr = float(rows[0].get("SR", 0.0))
    best = rows[0]
    idx = 0
    for i, row in enumerate(rows):
        try:
            sr_val = float(row.get("SR", 0.0))
        except ValueError:
            continue
        if sr_val > sr:
            sr = sr_val
            best = row
            idx = i
        if i >= 50:
            break
    p_stop = float(best.get("p_stop", best.get("p_stop", 0.26)))
    H_hi = float(best.get("H_hi", best.get("H_hi", 0.30)))
    d_min = float(best.get("d_min", best.get("d_min", 0.03)))
    return p_stop, H_hi, d_min


def run_command(config: RunConfig, force: bool) -> RunResult:
    if config.csv_path.exists() and config.json_path.exists() and not force:
        return parse_outputs(config)
    ensure_path(config.csv_path)
    ensure_path(config.json_path)
    cmd_argv = list(config.cmd)
    print("[run]", " ".join(shlex.quote(x) for x in cmd_argv))
    proc = subprocess.run(cmd_argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "ignore")
        if not msg:
            msg = proc.stdout.decode("utf-8", "ignore")
        return RunResult(config=config, success=False, error=msg.strip())
    return parse_outputs(config)


def parse_outputs(config: RunConfig) -> RunResult:
    if not config.json_path.exists():
        return RunResult(config=config, success=False, error="missing JSONL output")
    try:
        entries = list(read_jsonl(config.json_path))
    except Exception as exc:  # pragma: no cover
        return RunResult(config=config, success=False, error=str(exc))
    if not entries:
        return RunResult(config=config, success=False, error="empty output")

    sr_vals = []
    spl_vals = []
    ne_vals = []
    osr_vals = []
    triggers = 0
    probe_times: List[float] = []
    for entry in entries:
        sr_vals.append(float(entry.get("SR", 0.0)))
        spl_vals.append(float(entry.get("SPL", 0.0)))
        ne_vals.append(float(entry.get("NE", 0.0)))
        osr_vals.append(float(entry.get("OSR", 0.0)))
        if entry.get("uncert_trigger"):
            triggers += 1
        if "probe_time_ms" in entry:
            try:
                probe_times.append(float(entry["probe_time_ms"]))
            except (TypeError, ValueError):
                pass

    result = RunResult(
        config=config,
        success=True,
        sr=float(sum(sr_vals) / len(sr_vals)),
        spl=float(sum(spl_vals) / len(spl_vals)),
        ne=float(sum(ne_vals) / len(ne_vals)),
        osr=float(sum(osr_vals) / len(osr_vals)),
        trigger_ratio=triggers / len(entries) if entries else None,
        probe_time_ms=float(sum(probe_times) / len(probe_times)) if probe_times else None,
        entries=len(entries),
    )

    if config.csv_path.exists():
        try:
            with config.csv_path.open("r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            runtime_vals = []
            for row in rows:
                val = row.get("runtime_ms")
                if val:
                    runtime_vals.append(float(val))
            if runtime_vals:
                median_runtime = median(runtime_vals)
                ref = config.flags.get("baseline_runtime")
                if ref:
                    result.time_ratio = median_runtime / ref
                    result.probe_time_ms = median_runtime
        except Exception:
            pass

    return result


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_base_cmd(
    infer_path: Path,
    dataset: str,
    p_stop: float,
    H_hi: float,
    d_min: float,
    *,
    uncertainty: bool,
    extra_flags: Dict[str, Any],
    output_prefix: str,
) -> RunConfig:
    csv_path = Path(f"results/{output_prefix}.csv")
    json_path = Path(f"results/{output_prefix}.jsonl")
    cmd: List[str] = ["python", str(infer_path)]
    add_kv(cmd, "--mode", "beam")
    add_kv(cmd, "--split", dataset)
    add_kv(cmd, "--num_episodes", 200)
    add_kv(cmd, "--seed", 0)
    add_kv(cmd, "--beam_k", 5)
    add_kv(cmd, "--alpha", 0.7)
    add_flag(cmd, "--use_dedupe", True)
    add_flag(cmd, "--use_zigzag", True)
    add_kv(cmd, "--min_step_m", 0.6)
    add_flag(cmd, "--use_smartstop", True)
    add_flag(cmd, "--majority_stop", True)
    add_flag(cmd, "--need_heuristic_vote", True)
    add_kv(cmd, "--patience", 2)
    add_flag(cmd, "--entropy_smooth", True)
    add_kv(cmd, "--soft_dist", 3.2)
    add_kv(cmd, "--max_steps", 35)
    add_kv(cmd, "--enter_thresh", extra_flags.get("enter_thresh"))
    add_kv(cmd, "--hard_thresh", extra_flags.get("hard_thresh"))
    add_kv(cmd, "--min_gain_on_cross", extra_flags.get("min_gain_on_cross"))
    add_kv(cmd, "--p_stop", f"{p_stop:.2f}")
    add_kv(cmd, "--H_hi", f"{H_hi:.2f}")
    add_kv(cmd, "--d_min", f"{d_min:.2f}")
    add_kv(cmd, "--log", str(json_path))
    add_kv(cmd, "--output_csv", str(csv_path))
    if uncertainty:
        add_flag(cmd, "--use_uncertainty", True)
        add_kv(cmd, "--mc_N", extra_flags.get("mc_N", 6))
        add_kv(cmd, "--topk", extra_flags.get("topk", 3))
        add_kv(cmd, "--probe_len", extra_flags.get("probe_len", 2))
        add_kv(cmd, "--H_gate", f"{extra_flags.get('H_gate', 0.40):.2f}")
        add_kv(cmd, "--disagree_gate", f"{extra_flags.get('disagree_gate', 0.15):.2f}")
        add_kv(cmd, "--uncert_budget_steps", extra_flags.get("uncert_budget_steps", 8))
        add_kv(
            cmd,
            "--uncert_max_expands_per_step",
            extra_flags.get("uncert_max_expands_per_step", 3),
        )
        add_kv(cmd, "--time_guard_ms", extra_flags.get("time_guard_ms", 60))
    else:
        add_flag(cmd, "--use_uncertainty", False)

    return RunConfig(
        name=output_prefix,
        dataset=dataset,
        cmd=cmd,
        csv_path=csv_path,
        json_path=json_path,
        flags=extra_flags,
    )


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(str(cell)))
    header_line = " | ".join(str(headers[i]).ljust(widths[i]) for i in range(len(headers)))
    separator = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body = [" | ".join(str(row[i]).ljust(widths[i]) for i in range(len(headers))) for row in rows]
    return "\n".join([header_line, separator] + body)


def format_ratio(value: Optional[float]) -> str:
    if value is None or math.isnan(value):
        return "-"
    return f"{value:.2f}"


def format_percent(value: Optional[float]) -> str:
    if value is None or math.isnan(value):
        return "-"
    return f"{value * 100:.1f}%"


def write_summary(rows: List[Dict[str, Any]]) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(f"results/uncert_runner_summary_{timestamp}.csv")
    ensure_path(path)
    fieldnames = [
        "dataset",
        "config",
        "H_gate",
        "disagree_gate",
        "topk",
        "probe_len",
        "sr",
        "spl",
        "ne",
        "osr",
        "trigger_ratio",
        "probe_time_ms",
        "time_ratio",
        "status",
        "info",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[summary] wrote {path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    infer_path = Path(args.infer).resolve()
    if not infer_path.exists():
        print(f"[error] inference script not found: {infer_path}", file=sys.stderr)
        sys.exit(1)

    p_stop, H_hi, d_min = args.p_stop, args.H_hi, args.d_min
    if p_stop is None or H_hi is None or d_min is None:
        auto_p, auto_h, auto_d = load_best_from_csv()
        p_stop = p_stop if p_stop is not None else auto_p
        H_hi = H_hi if H_hi is not None else auto_h
        d_min = d_min if d_min is not None else auto_d

    summary_rows: List[Dict[str, Any]] = []

    baseline_seen_cfg = build_base_cmd(
        infer_path,
        "val_seen",
        p_stop,
        H_hi,
        d_min,
        uncertainty=False,
        extra_flags={},
        output_prefix="uncert_baseline_seen",
    )
    baseline_seen = run_command(baseline_seen_cfg, force=args.force)
    if not baseline_seen.success:
        print("[error] baseline seen failed:", baseline_seen.error, file=sys.stderr)
        summary_rows.append(
            {
                "dataset": "val_seen",
                "config": "baseline",
                "H_gate": "",
                "disagree_gate": "",
                "topk": "",
                "probe_len": "",
                "sr": "",
                "spl": "",
                "ne": "",
                "osr": "",
                "trigger_ratio": "",
                "probe_time_ms": "",
                "time_ratio": "",
                "status": "ERROR",
                "info": baseline_seen.error or "",
            }
        )
        write_summary(summary_rows)
        print("RESULT: FAIL_SEEN  next: retune_stop")
        return

    baseline_rows = [
        [
            "*baseline",
            "-",
            "-",
            "-",
            f"{baseline_seen.sr:.3f}",
            "-",
            f"{baseline_seen.spl:.3f}",
            "-",
            f"{baseline_seen.ne:.3f}",
            f"{baseline_seen.osr:.3f}",
            "-",
            "-",
            "-",
            "BASELINE",
        ]
    ]

    summary_rows.append(
        {
            "dataset": "val_seen",
            "config": "baseline",
            "H_gate": "",
            "disagree_gate": "",
            "topk": "",
            "probe_len": "",
            "sr": baseline_seen.sr,
            "spl": baseline_seen.spl,
            "ne": baseline_seen.ne,
            "osr": baseline_seen.osr,
            "trigger_ratio": baseline_seen.trigger_ratio,
            "probe_time_ms": baseline_seen.probe_time_ms,
            "time_ratio": baseline_seen.time_ratio,
            "status": "BASELINE",
            "info": "",
        }
    )

    h_gate_vals = [0.35, 0.40, 0.45]
    disagree_vals = [0.10, 0.15]
    topk_vals = [2, 3]
    probe_vals = [2, 3]
    if args.wide:
        h_gate_vals.append(0.50)
        disagree_vals.append(0.20)
        topk_vals.append(4)
        probe_vals.append(4)

    seen_results: List[RunResult] = []
    for H_gate in h_gate_vals:
        for disagree_gate in disagree_vals:
            for topk in topk_vals:
                for probe_len in probe_vals:
                    flags = {
                        "H_gate": H_gate,
                        "disagree_gate": disagree_gate,
                        "topk": topk,
                        "probe_len": probe_len,
                        "mc_N": 6,
                        "uncert_budget_steps": 10 if args.wide else 8,
                        "uncert_max_expands_per_step": 3,
                        "time_guard_ms": 60,
                        "baseline_runtime": 0.0,
                    }
                    name = f"uncert_seen_H{H_gate:.2f}_D{disagree_gate:.2f}_K{topk}_L{probe_len}"
                    cfg = build_base_cmd(
                        infer_path,
                        "val_seen",
                        p_stop,
                        H_hi,
                        d_min,
                        uncertainty=True,
                        extra_flags=flags,
                        output_prefix=name,
                    )
                    result = run_command(cfg, force=args.force)
                    seen_results.append(result)

    pass_candidates: List[RunResult] = []
    table_rows: List[List[str]] = []
    for result in seen_results:
        flags = result.config.flags
        status = "PASS"
        if not result.success:
            status = "ERROR"
        delta_sr = result.sr - baseline_seen.sr
        delta_spl = result.spl - baseline_seen.spl
        pass_A = delta_sr >= 0.02
        pass_B = delta_spl >= -0.01
        pass_C = (result.time_ratio is None) or (result.time_ratio <= 1.8)
        trig = result.trigger_ratio if result.trigger_ratio is not None else float("nan")
        pass_D = not math.isnan(trig) and 0.10 <= trig <= 0.40
        flags_info = json.dumps({"A": pass_A, "B": pass_B, "C": pass_C, "D": pass_D})

        row = [
            result.config.name,
            f"{flags['H_gate']:.2f}",
            f"{flags['disagree_gate']:.2f}",
            str(flags["topk"]),
            str(flags["probe_len"]),
            f"{result.sr:.3f}" if result.success else "-",
            f"{delta_sr:+.3f}" if result.success else "-",
            f"{result.spl:.3f}" if result.success else "-",
            f"{delta_spl:+.3f}" if result.success else "-",
            f"{result.ne:.3f}" if result.success else "-",
            f"{result.osr:.3f}" if result.success else "-",
            format_percent(result.trigger_ratio),
            format_ratio(result.time_ratio),
            status,
        ]
        table_rows.append(row)

        summary_rows.append(
            {
                "dataset": "val_seen",
                "config": result.config.name,
                "H_gate": flags["H_gate"],
                "disagree_gate": flags["disagree_gate"],
                "topk": flags["topk"],
                "probe_len": flags["probe_len"],
                "sr": result.sr,
                "spl": result.spl,
                "ne": result.ne,
                "osr": result.osr,
                "trigger_ratio": result.trigger_ratio,
                "probe_time_ms": result.probe_time_ms,
                "time_ratio": result.time_ratio,
                "status": status,
                "info": flags_info,
            }
        )

        if result.success and pass_A and pass_B and pass_C and pass_D:
            pass_candidates.append(result)

    table_rows.sort(key=lambda row: float(row[5]) if row[5] != "-" else -1.0, reverse=True)
    print("=== val_seen ===")
    headers = [
        "config",
        "H_gate",
        "disagree",
        "topk",
        "probe_len",
        "SR",
        "ΔSR",
        "SPL",
        "ΔSPL",
        "NE",
        "OSR",
        "trigger%",
        "time_x",
        "status",
    ]
    print(format_table(headers, baseline_rows + table_rows))

    if not pass_candidates:
        write_summary(summary_rows)
        print("RESULT: FAIL_SEEN  next: retune_stop")
        return

    pass_candidates.sort(key=lambda r: (r.sr, r.spl), reverse=True)
    best_seen_uncert = pass_candidates[0]
    best_flags = best_seen_uncert.config.flags

    baseline_unseen_cfg = build_base_cmd(
        infer_path,
        "val_unseen",
        p_stop,
        H_hi,
        d_min,
        uncertainty=False,
        extra_flags={},
        output_prefix="uncert_baseline_unseen",
    )
    baseline_unseen = run_command(baseline_unseen_cfg, force=args.force)
    if not baseline_unseen.success:
        summary_rows.append(
            {
                "dataset": "val_unseen",
                "config": "baseline",
                "H_gate": "",
                "disagree_gate": "",
                "topk": "",
                "probe_len": "",
                "sr": "",
                "spl": "",
                "ne": "",
                "osr": "",
                "trigger_ratio": "",
                "probe_time_ms": "",
                "time_ratio": "",
                "status": "ERROR",
                "info": baseline_unseen.error or "",
            }
        )
        write_summary(summary_rows)
        print("RESULT: FAIL_UNSEEN  next: retune_stop")
        return

    best_unseen_cfg = build_base_cmd(
        infer_path,
        "val_unseen",
        p_stop,
        H_hi,
        d_min,
        uncertainty=True,
        extra_flags=best_flags,
        output_prefix=f"{best_seen_uncert.config.name}_unseen",
    )
    best_unseen = run_command(best_unseen_cfg, force=args.force)

    delta_sr_unseen = best_unseen.sr - baseline_unseen.sr if best_unseen.success else float("-inf")
    delta_spl_unseen = best_unseen.spl - baseline_unseen.spl if best_unseen.success else float("-inf")
    pass_U = (
        best_unseen.success
        and delta_sr_unseen >= 0.01
        and delta_spl_unseen >= -0.01
        and (best_unseen.time_ratio is None or best_unseen.time_ratio <= 1.8)
    )

    unseen_rows: List[List[str]] = [
        [
            "*baseline",
            "-",
            "-",
            "-",
            f"{baseline_unseen.sr:.3f}",
            "-",
            f"{baseline_unseen.spl:.3f}",
            "-",
            f"{baseline_unseen.ne:.3f}",
            f"{baseline_unseen.osr:.3f}",
            "-",
            "-",
            "-",
            "BASELINE",
        ]
    ]
    unseen_rows.append(
        [
            best_unseen.config.name if best_unseen.success else "ERROR",
            f"{best_flags['H_gate']:.2f}",
            f"{best_flags['disagree_gate']:.2f}",
            str(best_flags["topk"]),
            str(best_flags["probe_len"]),
            f"{best_unseen.sr:.3f}" if best_unseen.success else "-",
            f"{delta_sr_unseen:+.3f}" if best_unseen.success else "-",
            f"{best_unseen.spl:.3f}" if best_unseen.success else "-",
            f"{delta_spl_unseen:+.3f}" if best_unseen.success else "-",
            f"{best_unseen.ne:.3f}" if best_unseen.success else "-",
            f"{best_unseen.osr:.3f}" if best_unseen.success else "-",
            format_percent(best_unseen.trigger_ratio),
            format_ratio(best_unseen.time_ratio),
            "PASS" if pass_U else ("ERROR" if not best_unseen.success else "FAIL"),
        ]
    )

    print("=== val_unseen ===")
    print(format_table(headers, unseen_rows))

    summary_rows.append(
        {
            "dataset": "val_unseen",
            "config": best_unseen.config.name if best_unseen.success else "ERROR",
            "H_gate": best_flags["H_gate"],
            "disagree_gate": best_flags["disagree_gate"],
            "topk": best_flags["topk"],
            "probe_len": best_flags["probe_len"],
            "sr": best_unseen.sr,
            "spl": best_unseen.spl,
            "ne": best_unseen.ne,
            "osr": best_unseen.osr,
            "trigger_ratio": best_unseen.trigger_ratio,
            "probe_time_ms": best_unseen.probe_time_ms,
            "time_ratio": best_unseen.time_ratio,
            "status": "PASS" if pass_U else ("ERROR" if not best_unseen.success else "FAIL"),
            "info": json.dumps({"U": pass_U, "ΔSR": delta_sr_unseen, "ΔSPL": delta_spl_unseen}),
        }
    )

    write_summary(summary_rows)

    if pass_U:
        print("RESULT: PASS  next: lock_uncert")
    else:
        if best_unseen.success:
            print("RESULT: FAIL_UNSEEN  next: retune_stop")
        else:
            print("RESULT: FAIL_UNSEEN  next: retune_stop")


if __name__ == "__main__":
    main()

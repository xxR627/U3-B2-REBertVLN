#!/usr/bin/env python3
"""Aggregate baseline and U3-B2 metrics into publication-ready tables."""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Dict, Iterable, List, Sequence, Optional

import numpy as np

Metric = Dict[str, float]

REQUIRED_COLS = ("SR", "SPL", "NE", "OSR")
OPTIONAL_COLS = (
    "rerank_used",
    "rerank_flip",
    "rerank_time_ms",
    "wall_time_s",
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    if not rows:
        raise ValueError(f"CSV has no rows: {path}")
    return rows


def _summarize_file(path: Path) -> Dict[str, float]:
    rows = _read_csv(path)
    n = len(rows)
    sums = {col: 0.0 for col in REQUIRED_COLS}
    rerank_used = 0.0
    rerank_flip = 0.0
    rerank_time_ms = 0.0
    wall_time = None
    for row in rows:
        for col in REQUIRED_COLS:
            sums[col] += float(row.get(col, 0.0) or 0.0)
        rerank_used += float(row.get("rerank_used", 0.0) or 0.0)
        rerank_flip += float(row.get("rerank_flip", 0.0) or 0.0)
        rerank_time_ms += float(row.get("rerank_time_ms", 0.0) or 0.0)
        wt = row.get("wall_time_s")
        if wt:
            wall_time = float(wt)
    stats = {f"{col.lower()}": sums[col] / n for col in REQUIRED_COLS}
    stats.update(
        {
            "episodes": float(n),
            "rerank_used_sum": rerank_used,
            "rerank_flip_sum": rerank_flip,
            "rerank_time_mean_ms": rerank_time_ms / n if n else 0.0,
            "wall_time": wall_time,
        }
    )
    return stats


def _collect(pattern: Sequence[str]) -> List[Path]:
    files: List[str] = []
    for pat in pattern:
        files.extend(glob.glob(pat))
    if not files:
        raise FileNotFoundError(f"No files matched patterns: {pattern}")
    return [Path(f) for f in sorted(files)]


def _load_group(patterns: Sequence[str], wall_times: Sequence[float] | None = None) -> List[Dict[str, float]]:
    files = _collect(patterns)
    stats_list = []
    for idx, file in enumerate(files):
        stats = _summarize_file(file)
        if wall_times is not None and idx < len(wall_times):
            stats["wall_time"] = wall_times[idx]
        stats_list.append(stats)
    return stats_list


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    avg = mean(values)
    if len(values) == 1:
        return avg, 0.0
    return avg, pstdev(values)


def _aggregate(stats_list: List[Dict[str, float]]) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for col in ("sr", "spl", "ne", "osr"):
        vals = [s[col] for s in stats_list]
        agg[f"{col}_mean"], agg[f"{col}_std"] = _mean_std(vals)
    total_eps = sum(s["episodes"] for s in stats_list)
    if total_eps == 0:
        raise ValueError("No episodes found when aggregating metrics")
    agg["rerank_used_pct"] = 100.0 * sum(s["rerank_used_sum"] for s in stats_list) / total_eps
    agg["rerank_flip_pct"] = 100.0 * sum(s["rerank_flip_sum"] for s in stats_list) / total_eps
    agg["rerank_time_mean_ms"] = mean([s["rerank_time_mean_ms"] for s in stats_list]) if stats_list else 0.0
    agg["wall_times"] = [s.get("wall_time") for s in stats_list]
    return agg


def _format_value(value: float, std: float = 0.0) -> str:
    if std <= 0.0:
        return f"{value:.3f}"
    return f"{value:.3f} ± {std:.3f}"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _compute_runtime_ratio(baseline_times: Sequence[float], b2_times: Sequence[float]) -> float | None:
    if not baseline_times or not b2_times:
        return None
    pairs = [b2 / base for base, b2 in zip(baseline_times, b2_times) if base]
    if not pairs:
        return None
    return mean(pairs)


def _write_tables(out_dir: Path, rows: List[List[str]], csv_header: List[str]) -> None:
    out_md = out_dir / "main_table.md"
    out_csv = out_dir / "main_table.csv"
    out_tex = out_dir / "main_table.tex"

    # Markdown
    with out_md.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(csv_header) + " |\n")
        f.write("|" + "---|" * len(csv_header) + "\n")
        for row in rows:
            f.write("| " + " | ".join(row) + " |\n")

    # CSV
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(rows)

    # LaTeX
    with out_tex.open("w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l l c c c c c c c}\n")
        f.write(" ".join(["\\toprule\n", " & ".join(csv_header) + " \\\\ \n", "\\midrule\n"]))
        for row in rows:
            f.write(" & ".join(row) + " \\\\ \n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def calibrate_conf(dump_path: str, metric: str, alpha: float, conf_out: str) -> None:
    margins: List[float] = []
    with open(dump_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            flip_attempted = int(float(record.get("flip_attempted", record.get("rerank_flip", 0) or 0)))
            if not flip_attempted:
                continue
            value = record.get(metric, record.get("cvar_margin"))
            if value is None:
                continue
            try:
                margins.append(float(value))
            except ValueError:
                continue
    if not margins:
        raise SystemExit(f"No flip samples with metric '{metric}' in {dump_path}; calibration aborted.")
    threshold = float(np.quantile(margins, max(0.0, min(1.0, 1.0 - alpha))))
    if not math.isfinite(threshold):
        threshold = 0.0
    payload = {
        "metric": metric,
        "alpha": alpha,
        "threshold": threshold,
        "n_flips": len(margins),
    }
    out_dir = os.path.dirname(conf_out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(conf_out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(
        "[report] Conformal calibration written to {path}: threshold={thr:.6f}, flips={flips}".format(
            path=conf_out, thr=threshold, flips=len(margins)
        )
    )


def _safe_mean(values: Iterable[float]) -> float:
    seq = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not seq:
        return float("nan")
    return float(sum(seq) / len(seq))


def _safe_list_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def _mean_or_none(values: List[float]) -> Optional[float]:
    return _safe_list_mean(values)


def _get_first_float(rec: Dict[str, Any], names: Sequence[str], default: Optional[float] = None) -> Optional[float]:
    for name in names:
        if name not in rec:
            continue
        value = rec.get(name)
        if value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default


def _delta(final: Optional[float], baseline: Optional[float], invert: bool = False) -> Optional[float]:
    if final is None or baseline is None:
        return None
    return (baseline - final) if invert else (final - baseline)


def summarize_jsonl_file(path: Path, conf_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not records:
        raise SystemExit(f"No valid JSON records in {path}")

    sr_base_fields = ["duet_baseline_sr", "baseline_sr", "sr_baseline", "sr_base", "SR"]
    sr_final_fields = ["final_sr", "sr", "SR", "success", "sr_final"]
    ne_base_fields = ["baseline_ne", "duet_ne", "duet_baseline_ne", "ne", "NE"]
    ne_final_fields = ["final_ne", "ne_final", "NE"]
    spl_base_fields = ["baseline_spl", "spl_baseline"]
    spl_final_fields = ["final_spl", "spl", "SPL"]
    osr_base_fields = ["baseline_osr", "osr_baseline", "OSR_base", "OSR"]
    osr_final_fields = ["final_osr", "osr", "OSR"]
    collision_fields = [
        "collision_final",
        "collision_rerank",
        "collision",
        "collisions",
        "collision_baseline",
    ]

    baseline_sr_vals: List[float] = []
    final_sr_vals: List[float] = []
    baseline_ne_vals: List[float] = []
    final_ne_vals: List[float] = []
    baseline_spl_vals: List[float] = []
    final_spl_vals: List[float] = []
    baseline_osr_vals: List[float] = []
    final_osr_vals: List[float] = []
    runtime_vals: List[float] = []
    collision_flags: List[float] = []

    attempts = 0
    flips = 0
    good_flips = 0
    bad_flips = 0
    conformal_used = 0
    conformal_pass = 0

    for rec in records:
        baseline_sr = _get_first_float(rec, sr_base_fields, 0.0) or 0.0
        final_sr = _get_first_float(rec, sr_final_fields, baseline_sr)
        baseline_sr_vals.append(baseline_sr)
        final_sr_vals.append(final_sr if final_sr is not None else baseline_sr)

        baseline_ne = _get_first_float(rec, ne_base_fields, None)
        final_ne = _get_first_float(rec, ne_final_fields, baseline_ne)
        if baseline_ne is not None:
            baseline_ne_vals.append(baseline_ne)
        if final_ne is not None:
            final_ne_vals.append(final_ne)

        baseline_spl = _get_first_float(rec, spl_base_fields, None)
        final_spl = _get_first_float(rec, spl_final_fields, baseline_spl)
        if baseline_spl is not None:
            baseline_spl_vals.append(baseline_spl)
        if final_spl is not None:
            final_spl_vals.append(final_spl)

        baseline_osr = _get_first_float(rec, osr_base_fields, None)
        final_osr = _get_first_float(rec, osr_final_fields, baseline_osr)
        if baseline_osr is not None:
            baseline_osr_vals.append(baseline_osr)
        if final_osr is not None:
            final_osr_vals.append(final_osr)

        runtime = rec.get("runtime_x")
        if runtime is not None and runtime != "":
            try:
                runtime_vals.append(float(runtime))
            except ValueError:
                pass

        attempt_flag = int(float(rec.get("rerank_used", rec.get("flip_attempted", rec.get("override_used", 0)) or 0)))
        if attempt_flag:
            attempts += 1
        flip_flag = int(float(rec.get("rerank_flip", rec.get("flip_used", 0) or 0)))
        if flip_flag:
            flips += 1
            if int(float(rec.get("flip_is_good", 0))):
                good_flips += 1
            else:
                bad_flips += 1

        conformal_used_flag = int(float(rec.get("conformal_used", rec.get("use_conformal", 0) or 0)))
        if conformal_used_flag:
            conformal_used += 1
        conf_pass_flag = int(float(rec.get("conf_pass", 0) or 0))
        if conf_pass_flag:
            conformal_pass += 1

        collision_val = _get_first_float(rec, collision_fields, 0.0)
        if collision_val is not None:
            collision_flags.append(1.0 if collision_val > 0 else 0.0)

    episodes = len(records)
    baseline_sr_mean = _mean_or_none(baseline_sr_vals) or 0.0
    final_sr_mean = _mean_or_none(final_sr_vals) or 0.0
    baseline_ne_mean = _mean_or_none(baseline_ne_vals)
    final_ne_mean = _mean_or_none(final_ne_vals)
    baseline_spl_mean = _mean_or_none(baseline_spl_vals)
    final_spl_mean = _mean_or_none(final_spl_vals)
    baseline_osr_mean = _mean_or_none(baseline_osr_vals)
    final_osr_mean = _mean_or_none(final_osr_vals)
    runtime_median = median(runtime_vals) if runtime_vals else None
    runtime_mean = _mean_or_none(runtime_vals)

    summary: Dict[str, Any] = {
        "file": str(path),
        "episodes": float(episodes),
        "baseline_sr": baseline_sr_mean,
        "final_sr": final_sr_mean,
        "delta_sr": final_sr_mean - baseline_sr_mean,
        "baseline_ne": baseline_ne_mean,
        "final_ne": final_ne_mean,
        "delta_ne": _delta(final_ne_mean, baseline_ne_mean, invert=True),
        "baseline_spl": baseline_spl_mean,
        "final_spl": final_spl_mean,
        "delta_spl": _delta(final_spl_mean, baseline_spl_mean),
        "baseline_osr": baseline_osr_mean,
        "final_osr": final_osr_mean,
        "delta_osr": _delta(final_osr_mean, baseline_osr_mean),
        "runtime_median": runtime_median,
        "runtime_mean": runtime_mean,
        "attempted_flips": attempts,
        "accepted_flips": flips,
        "good_flips": good_flips,
        "bad_flips": bad_flips,
        "conformal_used": conformal_used,
        "conformal_pass": conformal_pass,
        "flip_attempt_pct": 100.0 * attempts / episodes if episodes else 0.0,
        "flip_accept_pct": 100.0 * flips / episodes if episodes else 0.0,
        "flip_accept_given_attempt_pct": 100.0 * flips / max(1, attempts),
        "good_flip_pct": 100.0 * good_flips / episodes if episodes else 0.0,
        "good_flip_rate": good_flips / max(1, flips) if flips else 0.0,
        "bad_flip_rate": bad_flips / max(1, flips) if flips else 0.0,
        "conformal_used_pct": 100.0 * conformal_used / episodes if episodes else 0.0,
        "conformal_pass_pct": 100.0 * conformal_pass / episodes if episodes else 0.0,
        "coll_ep_rate": _mean_or_none(collision_flags),
    }

    if conf_data:
        summary["conf_alpha"] = conf_data.get("alpha")
        summary["conf_q"] = conf_data.get("threshold")
        summary["score_field"] = conf_data.get("score_field")
        summary["conf_bad_rate"] = conf_data.get("bad_flip_rate")
        summary["conf_sr_with"] = conf_data.get("sr_with_spp")
        summary["conf_sr_no_spp"] = conf_data.get("sr_no_spp")
        summary["conf_baseline_sr"] = conf_data.get("baseline_sr")
    else:
        summary["conf_alpha"] = None
        summary["conf_q"] = None
        summary["score_field"] = None
        summary["conf_bad_rate"] = None
        summary["conf_sr_with"] = None
        summary["conf_sr_no_spp"] = None
        summary["conf_baseline_sr"] = None

    if summary.get("score_field") is None:
        for candidate in ("spp_score", "score_margin", "cvar_margin"):
            if any(candidate in rec for rec in records):
                summary["score_field"] = candidate
                break

    return summary


def _collect_json_records(patterns: Sequence[str]) -> List[Dict[str, Any]]:
    files: List[str] = []
    for pattern in patterns:
        files.extend(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No dump files matched patterns: {patterns}")
    records: List[Dict[str, Any]] = []
    for file in sorted(files):
        with open(file, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not records:
        raise SystemExit("No valid JSONL records loaded from dumps")
    return records


def _prepare_conf_list(conf_paths: Optional[Sequence[str]], n_files: int) -> List[Optional[str]]:
    if not conf_paths:
        return [None] * n_files
    conf_paths = list(conf_paths)
    if len(conf_paths) == 1 and n_files > 1:
        return conf_paths * n_files
    if len(conf_paths) == n_files:
        return conf_paths
    raise SystemExit("Number of --conf paths must be 1 or match number of dumps")


def _format_stat_value(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "N/A"
        return f"{value:.4f}"
    return str(value)


def _write_markdown_table(out_path: Path, summaries: List[Dict[str, Any]], keys: List[str]) -> None:
    header = ["file"] + keys
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(header) + " |\n")
        handle.write("|" + "---|" * len(header) + "\n")
        for summary in summaries:
            row = [summary.get("file", "")] + [summary.get(k) for k in keys]
            handle.write("| " + " | ".join(_format_stat_value(v) for v in row) + " |\n")


def aggregate_dumps(patterns: Sequence[str], print_keys: str, conf_paths: Optional[Sequence[str]], md_path: Optional[str]) -> None:
    files = _collect(patterns)
    conf_list = _prepare_conf_list(conf_paths, len(files))
    summaries: List[Dict[str, Any]] = []
    for idx, file in enumerate(files):
        conf_data = None
        conf_file = conf_list[idx]
        if conf_file:
            try:
                conf_data = json.load(open(conf_file, "r", encoding="utf-8"))
            except Exception:
                conf_data = None
        summary = summarize_jsonl_file(file, conf_data)
        summaries.append(summary)

    default_keys = [
        "episodes",
        "baseline_sr",
        "final_sr",
        "delta_sr",
        "baseline_ne",
        "final_ne",
        "delta_ne",
        "baseline_spl",
        "final_spl",
        "delta_spl",
        "baseline_osr",
        "final_osr",
        "delta_osr",
        "attempted_flips",
        "accepted_flips",
        "good_flips",
        "bad_flips",
        "flip_attempt_pct",
        "flip_accept_pct",
        "flip_accept_given_attempt_pct",
        "good_flip_rate",
        "bad_flip_rate",
        "coll_ep_rate",
        "conformal_used_pct",
        "conformal_pass_pct",
        "runtime_median",
        "runtime_mean",
        "score_field",
        "conf_alpha",
        "conf_q",
        "conf_bad_rate",
    ]
    keys = [k.strip() for k in print_keys.split(",") if k.strip()] if print_keys else default_keys

    for summary in summaries:
        print(f"[dump] {summary['file']}")
        for key in keys:
            print(f"  {key}={_format_stat_value(summary.get(key))}")

    if md_path:
        _write_markdown_table(Path(md_path), summaries, keys)


def _load_csv_rows(patterns: Sequence[str]) -> tuple[List[Dict[str, str]], List[Path]]:
    files = _collect(patterns)
    rows: List[Dict[str, str]] = []
    for file in files:
        rows.extend(_read_csv(file))
    return rows, files


def _column(series: List[Dict[str, str]], *names: str) -> List[float]:
    for name in names:
        vals: List[float] = []
        for row in series:
            value = row.get(name)
            if value is None or value == "":
                continue
            try:
                vals.append(float(value))
            except ValueError:
                continue
        if vals:
            return vals
    return []


def aggregate_inputs(patterns: Sequence[str], print_keys: str) -> None:
    rows, files = _load_csv_rows(patterns)
    if not rows:
        raise SystemExit(f"No rows found in inputs: {patterns}")
    agg = _aggregate_rows(rows)
    agg["files"] = [str(p) for p in files]
    keys = [k.strip() for k in print_keys.split(",") if k.strip()] if print_keys else [
        "sr_mean",
        "spl_mean",
        "ne_mean",
        "runtime_ratio_mean",
        "rerank_used_pct",
        "rerank_flip_pct",
    ]
    for key in keys:
        value = agg.get(key)
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            print(f"{key}=N/A")
        else:
            if isinstance(value, float):
                print(f"{key}={value:.6f}")
            else:
                print(f"{key}={value}")


def _aggregate_rows(rows: List[Dict[str, str]]) -> Dict[str, float]:
    episodes = len(rows)
    agg: Dict[str, float] = {}
    agg["sr_mean"] = _safe_mean(_column(rows, "SR", "sr"))
    agg["spl_mean"] = _safe_mean(_column(rows, "SPL", "spl"))
    agg["ne_mean"] = _safe_mean(_column(rows, "NE", "ne"))
    agg["runtime_ratio_mean"] = _safe_mean(_column(rows, "runtime_ratio", "runtime_ratio_mean"))
    rerank_used = _column(rows, "rerank_used")
    rerank_flip = _column(rows, "rerank_flip")
    agg["rerank_used_pct"] = 100.0 * sum(rerank_used) / episodes if episodes else 0.0
    agg["rerank_flip_pct"] = 100.0 * sum(rerank_flip) / episodes if episodes else 0.0
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate VLN report tables")
    parser.add_argument("--baseline-unseen", nargs="+")
    parser.add_argument("--b2-unseen", nargs="+")
    parser.add_argument("--baseline-seen", nargs="+")
    parser.add_argument("--b2-seen", nargs="+")
    parser.add_argument("--out-dir")
    parser.add_argument("--baseline-unseen-wall-times", nargs="*", type=float)
    parser.add_argument("--b2-unseen-wall-times", nargs="*", type=float)
    parser.add_argument("--baseline-seen-wall-time", type=float)
    parser.add_argument("--b2-seen-wall-time", type=float)
    parser.add_argument("--calibrate-conf", action="store_true", help="Calibrate conformal threshold from JSONL dump")
    parser.add_argument("--dump", type=str, help="Path to JSONL dump for calibration/aggregation")
    parser.add_argument("--metric", type=str, default="cvar_margin", help="Metric used for conformal calibration")
    parser.add_argument("--alpha", type=float, default=0.10, help="Target alpha for conformal calibration")
    parser.add_argument("--conf-out", type=str, help="Output JSON path for calibrated conformal threshold")
    parser.add_argument("--inputs", nargs="+", help="CSV inputs for aggregation mode")
    parser.add_argument("--print", dest="print_keys", type=str, default="", help="Comma separated metrics to print in aggregation mode")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate JSONL dumps instead of CSVs")
    parser.add_argument("--dumps", nargs="+", help="Glob patterns for JSONL dumps when using --aggregate")
    parser.add_argument("--conf", nargs="*", help="Optional conformal JSON paths (one or same count as dumps)")
    parser.add_argument("--to-md", type=str, default=None, help="Optional Markdown table output path")
    args = parser.parse_args()

    if args.calibrate_conf:
        if not args.dump or not args.conf_out:
            raise SystemExit("--calibrate-conf requires --dump and --conf-out")
        calibrate_conf(args.dump, args.metric, args.alpha, args.conf_out)
        return

    if args.aggregate:
        if not args.dumps:
            raise SystemExit("--aggregate requires --dumps <glob ...>")
        aggregate_dumps(args.dumps, args.print_keys, args.conf, args.to_md)
        return

    if args.inputs:
        aggregate_inputs(args.inputs, args.print_keys)
        return

    required = (args.baseline_unseen, args.b2_unseen, args.baseline_seen, args.b2_seen, args.out_dir)
    if not all(required):
        raise SystemExit(
            "Baseline/B2 comparison mode requires --baseline-unseen/--b2-unseen/--baseline-seen/--b2-seen/--out-dir"
        )

    baseline_unseen_stats = _load_group(args.baseline_unseen, args.baseline_unseen_wall_times)
    b2_unseen_stats = _load_group(args.b2_unseen, args.b2_unseen_wall_times)
    baseline_seen_stats = _load_group(args.baseline_seen, [args.baseline_seen_wall_time] if args.baseline_seen_wall_time else None)
    b2_seen_stats = _load_group(args.b2_seen, [args.b2_seen_wall_time] if args.b2_seen_wall_time else None)

    baseline_unseen = _aggregate(baseline_unseen_stats)
    b2_unseen = _aggregate(b2_unseen_stats)
    baseline_seen = _aggregate(baseline_seen_stats)
    b2_seen = _aggregate(b2_seen_stats)

    unseen_runtime = _compute_runtime_ratio(
        baseline_unseen.get("wall_times", []),
        b2_unseen.get("wall_times", []),
    )
    seen_runtime = _compute_runtime_ratio(
        baseline_seen.get("wall_times", []),
        b2_seen.get("wall_times", []),
    )

    # Validate expected numbers if available
    def _check_close(name: str, value: float, expected: float, tol: float = 1e-6) -> None:
        if math.isfinite(expected) and abs(value - expected) > tol:
            raise AssertionError(f"{name} expected {expected}, got {value}")

    _check_close("Unseen baseline SR", baseline_unseen["sr_mean"], 0.605)
    _check_close("Unseen B2 SR", b2_unseen["sr_mean"], 0.62)
    _check_close("Seen baseline SR", baseline_seen["sr_mean"], 0.685)
    _check_close("Seen B2 SR", b2_seen["sr_mean"], 0.685)

    def _row(split: str, method: str, stats_src: Dict[str, float], stds: bool, runtime: float | None, is_baseline: bool) -> List[str]:
        sr = _format_value(stats_src["sr_mean"], stats_src.get("sr_std", 0.0) if stds else 0.0)
        spl = _format_value(stats_src["spl_mean"], stats_src.get("spl_std", 0.0) if stds else 0.0)
        ne = _format_value(stats_src["ne_mean"], stats_src.get("ne_std", 0.0) if stds else 0.0)
        osr = _format_value(stats_src["osr_mean"], stats_src.get("osr_std", 0.0) if stds else 0.0)
        flip = f"{stats_src['rerank_flip_pct']:.1f}%" if not is_baseline else "0.0%"
        used = f"{stats_src['rerank_used_pct']:.1f}%" if not is_baseline else "0.0%"
        runtime_str = "1.00×" if is_baseline else (f"{runtime:.2f}×" if runtime else "N/A")
        return [split, method, sr, spl, ne, osr, flip, used, runtime_str]

    headers = ["Split", "Method", "SR (↑)", "SPL (↑)", "NE (↓)", "OSR", "flip %", "rerank_used %", "Runtime×"]
    rows = [
        _row("Seen", "Baseline", baseline_seen, False, 1.0, True),
        _row("Seen", "U3-B2", b2_seen, False, seen_runtime, False),
        _row("Unseen", "Baseline", baseline_unseen, True, 1.0, True),
        _row("Unseen", "U3-B2", b2_unseen, True, unseen_runtime, False),
    ]

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    _write_tables(out_dir, rows, headers)
    print(f"Main tables written to {out_dir}")


if __name__ == "__main__":
    main()

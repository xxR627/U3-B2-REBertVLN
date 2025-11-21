#!/usr/bin/env python3
"""
Offline tuner for S++ thresholds.

Example (DUET):
    python tools/tune_spp_threshold.py \
        --dump results/duet_rerank_val_seen_push.jsonl \
        --alpha 0.10 \
        --backbone duet \
        --score-field spp_score \
        --out results/conf_duet_alpha010_push.json

Example (ReBERT):
    python tools/tune_spp_threshold.py \
        --dump results/vlnbert_rerank_val_seen_push.jsonl \
        --alpha 0.05 \
        --backbone vlnbert \
        --score-field score_margin \
        --out results/conf_vlnbert_alpha005_push.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

BACKBONE_BASELINE_FIELD = {
    "duet": "duet_baseline_sr",
    "vlnbert": "baseline_sr",
    "ce": "baseline_sr",
}

DEFAULT_SCORE_FIELD = "spp_score"
SCORE_FALLBACKS = ["spp_score", "score_margin", "cvar_margin"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select S++ threshold under bad-flip constraint.")
    parser.add_argument("--dump", required=True, help="Path to JSONL log (val_seen, no S++).")
    parser.add_argument("--alpha", type=float, required=True, help="Max allowed bad flip rate.")
    parser.add_argument(
        "--score-field",
        default=DEFAULT_SCORE_FIELD,
        help=f"Score field to use (default: {DEFAULT_SCORE_FIELD}).",
    )
    parser.add_argument(
        "--backbone",
        required=True,
        choices=sorted(BACKBONE_BASELINE_FIELD.keys()),
        help="Backbone type to pick baseline SR field.",
    )
    parser.add_argument("--out", required=True, help="Output JSON path for tuned threshold.")
    parser.add_argument(
        "--min-accepted",
        type=int,
        default=10,
        help="Minimum accepted flips required for a threshold to be valid.",
    )
    parser.add_argument(
        "--baseline-dump",
        help="Optional baseline JSONL to provide per-instruction SR for flip comparison.",
    )
    parser.add_argument(
        "--strict-alpha",
        action="store_true",
        help="Record the full SR/bad-rate sweep curve for diagnostics.",
    )
    parser.add_argument(
        "--curve-out",
        type=str,
        help="Optional JSON file for sweep curve data (default: <out>_curve.json).",
    )
    parser.add_argument(
        "--plot",
        type=str,
        help="Optional path to save an SR-vs-bad-rate plot (requires matplotlib).",
    )
    return parser.parse_args()


def resolve_score_fields(requested: str) -> List[str]:
    name = (requested or "").strip()
    if not name:
        return SCORE_FALLBACKS
    lowered = name.lower()
    if lowered == "auto":
        return SCORE_FALLBACKS
    if name == DEFAULT_SCORE_FIELD:
        return SCORE_FALLBACKS
    if name == "score_margin":
        return ["score_margin", "cvar_margin"]
    if name == "cvar_margin":
        return ["cvar_margin"]
    return [name]


def default_curve_path(out_path: str) -> str:
    root, ext = os.path.splitext(out_path)
    suffix = "_curve.json"
    if ext:
        return root + suffix
    return out_path + suffix


def write_curve(points: List[Dict[str, Any]], path: str, meta: Dict[str, Any]) -> None:
    payload = {"meta": meta, "points": points}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[tune_spp] sweep curve written to {path}")


def maybe_plot_curve(
    points: List[Dict[str, Any]],
    plot_path: Optional[str],
    alpha: float,
    highlight: Optional[Dict[str, float]],
    backbone: str,
) -> None:
    if not plot_path:
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("[tune_spp] matplotlib not available; skipping plot output.")
        return
    set_paper_style()
    eligible = [p for p in points if p.get("eligible")]
    source = eligible if eligible else points
    if not source:
        return
    sorted_points = sorted(source, key=lambda p: float(p.get("bad_rate", 0.0)))
    if len(sorted_points) > 50:
        step = max(1, len(sorted_points) // 50)
        sampled = sorted_points[::step]
        if sampled[-1] is not sorted_points[-1]:
            sampled.append(sorted_points[-1])
    else:
        sampled = sorted_points
    xs = [float(p.get("bad_rate", 0.0)) for p in sampled]
    ys = [float(p.get("sr_with", 0.0)) for p in sampled]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(
        xs,
        ys,
        color="#5B8FF9",
        linewidth=1.0,
        marker="o",
        markersize=3,
        label="SR sweep",
    )
    ax.axvline(alpha, color="#D9544D", linestyle="--", linewidth=1.0, label=f"target α = {alpha:.2f}")
    if highlight and math.isfinite(highlight.get("bad_rate", float("nan"))):
        hx = highlight["bad_rate"]
        hy = highlight["sr"]
        ax.scatter([hx], [hy], color="#2A9D8F", s=32, zorder=5, label="selected q")
        ax.annotate(
            f"SR={hy:.3f}",
            (hx, hy),
            textcoords="offset points",
            xytext=(4, 6),
            fontsize=7,
        )
    y_min, y_max = min(ys), max(ys)
    y_pad = max((y_max - y_min) * 0.08, 0.002)
    ax.set_ylim(max(0.0, y_min - y_pad), y_max + y_pad)
    max_bad = max(xs) if xs else alpha
    upper = max_bad + (0.01 if backbone == "vlnbert" else 0.02)
    if backbone == "vlnbert":
        upper = min(0.15, upper)
    ax.set_xlim(0, max(upper, 0.02))
    ax.set_xlabel("bad_flip_rate")
    ax.set_ylabel("SR")
    ax.set_title(f"SR vs bad flip rate ({backbone.upper()}, val_seen)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    out_path = Path(plot_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[tune_spp] sweep plot saved to {out_path}")


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No data loaded from {path}")
    return rows


def compute_prefix_threshold(score_curr: float, score_next: Optional[float]) -> float:
    if score_next is None:
        return score_curr - 1e-9
    if math.isclose(score_curr, score_next, rel_tol=1e-9, abs_tol=1e-9):
        # Should not happen because we only call when scores differ,
        # but guard anyway.
        return score_curr - 1e-9
    return 0.5 * (score_curr + score_next)


def load_baseline_map(path: Optional[str]) -> Dict[str, float]:
    mapping: Dict[str, float] = {}
    if not path:
        return mapping
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            instr = record.get("instr_id")
            if not instr:
                continue
            sr_value = record.get("baseline_sr", record.get("SR", record.get("sr")))
            if sr_value is None:
                continue
            try:
                mapping[instr] = float(sr_value)
            except (TypeError, ValueError):
                continue
    return mapping


def main() -> None:
    args = parse_args()
    rows = load_rows(args.dump)
    baseline_field = BACKBONE_BASELINE_FIELD[args.backbone]
    score_field_requested = args.score_field
    score_field_options = resolve_score_fields(score_field_requested)
    score_field_used: Optional[str] = None
    min_accepted = max(1, args.min_accepted)
    alpha = args.alpha

    baseline_map = load_baseline_map(args.baseline_dump)
    total_eps = len(rows)
    baseline_vals: List[float] = []
    final_vals: List[float] = []
    candidates: List[Dict[str, Any]] = []

    flip_fields = ["rerank_flip", "flip_used", "rerank_used"]
    # Determine which flip flag actually has positive examples
    field_counts: Dict[str, int] = {ff: 0 for ff in flip_fields}
    for row in rows:
        for ff in flip_fields:
            if int(row.get(ff, 0)) == 1:
                field_counts[ff] += 1
    flip_field_used: Optional[str] = None
    for ff in flip_fields:
        if field_counts.get(ff, 0) > 0:
            flip_field_used = ff
            break

    EPS_CMP = 1e-9
    for row in rows:
        instr_id = row.get("instr_id")
        baseline = None
        if baseline_field in row and row[baseline_field] is not None:
            baseline = float(row[baseline_field])
        elif instr_id and instr_id in baseline_map:
            baseline = baseline_map[instr_id]
        else:
            fallback = row.get("duet_baseline_sr", row.get("baseline_sr", row.get("SR")))
            if fallback is not None:
                baseline = float(fallback)
        if baseline is None:
            raise KeyError(f"Row missing baseline field '{baseline_field}' and no fallback for {row.keys()}")
        final_value = row.get("final_sr", row.get("SR", baseline))
        final = float(final_value if final_value is not None else baseline)
        baseline_vals.append(baseline)
        final_vals.append(final)
        if flip_field_used is None:
            flip_flag = 0
        else:
            flip_flag = int(row.get(flip_field_used, 0))
        if flip_flag != 1:
            continue
        score_value = None
        chosen_field = None
        for field in score_field_options:
            if field not in row or row[field] is None:
                continue
            try:
                score_value = float(row[field])
                chosen_field = field
                break
            except (TypeError, ValueError):
                continue
        if score_value is None:
            continue
        if score_field_used is None and chosen_field is not None:
            score_field_used = chosen_field
        flip_good_raw = row.get("flip_is_good")
        if flip_good_raw is None and baseline is not None:
            flip_good_raw = 1 if final >= baseline - EPS_CMP else 0
        flip_good = int(flip_good_raw or 0)
        delta = final - baseline
        candidates.append(
            {
                "score": float(score_value),
                "delta": delta,
                "is_bad": 0 if flip_good else 1,
            }
        )

    if not candidates:
        raise ValueError("No flip candidates found (checked fields: rerank_flip / flip_used / rerank_used).")

    if flip_field_used:
        print(f"[tune_spp] using flip flag field: {flip_field_used} (candidates={len(candidates)})")

    candidates.sort(key=lambda x: x["score"], reverse=True)

    baseline_sum = sum(baseline_vals)
    delta_total = sum(c["delta"] for c in candidates)
    sr_baseline = baseline_sum / total_eps
    sr_no_spp = (baseline_sum + delta_total) / total_eps

    prefix_delta: List[float] = []
    prefix_bad: List[int] = []
    delta_cum = 0.0
    bad_cum = 0
    for cand in candidates:
        delta_cum += cand["delta"]
        bad_cum += cand["is_bad"]
        prefix_delta.append(delta_cum)
        prefix_bad.append(bad_cum)

    curve_points: List[Dict[str, Any]] = []
    best_choice: Optional[Dict[str, Any]] = None
    n = len(candidates)
    EPS = 1e-9
    for idx in range(n):
        # Only evaluate when next score is strictly smaller (i.e., new threshold region)
        next_score = candidates[idx + 1]["score"] if idx + 1 < n else None
        if next_score is not None and math.isclose(next_score, candidates[idx]["score"], rel_tol=1e-9, abs_tol=1e-9):
            continue

        accepted = idx + 1
        bad = prefix_bad[idx]
        bad_rate = bad / accepted
        threshold = compute_prefix_threshold(candidates[idx]["score"], next_score)
        delta_sum = prefix_delta[idx]
        sr_with = (baseline_sum + delta_sum) / total_eps
        point = {
            "index": idx,
            "threshold": threshold,
            "accepted": accepted,
            "bad_flips": bad,
            "bad_rate": bad_rate,
            "sr_with": sr_with,
            "sr_delta_vs_baseline": sr_with - sr_baseline,
            "sr_delta_vs_no_spp": sr_with - sr_no_spp,
            "coverage_pct": 100.0 * accepted / total_eps,
        }
        enough_flips = accepted >= min_accepted
        passes_alpha = bad_rate <= alpha + 1e-12
        point["eligible"] = int(enough_flips)
        point["passes_alpha"] = int(passes_alpha)
        point["qualifies"] = int(enough_flips and passes_alpha)
        curve_points.append(point)

        if not enough_flips or not passes_alpha:
            continue

        choice = {
            "threshold": threshold,
            "accepted": accepted,
            "bad": bad,
            "bad_rate": bad_rate,
            "sr_with": sr_with,
        }
        if best_choice is None:
            best_choice = choice
        else:
            curr = best_choice["sr_with"]
            if sr_with > curr + EPS:
                best_choice = choice
            elif abs(sr_with - curr) <= 1e-8 and accepted > best_choice.get("accepted", 0):
                # Tie in SR: prefer threshold with more accepted flips (larger coverage)
                best_choice = choice

    if best_choice is None:
        print(
            "[tuner] No threshold satisfies bad_flip_rate <= {:.3f}. "
            "Falling back to 'reject all flips' (baseline).".format(alpha)
        )
        best_choice = {
            "threshold": float("inf"),
            "accepted": 0,
            "bad": 0,
            "bad_rate": 0.0,
            "sr_with": sr_baseline,
        }

    accepted = best_choice["accepted"]
    bad = best_choice["bad"]
    bad_rate = best_choice["bad_rate"]
    sr_with = best_choice["sr_with"]
    threshold = best_choice["threshold"]

    print("=== S++ Threshold Tuning Summary ===")
    print(f"Dump file         : {os.path.basename(args.dump)}")
    print(f"Backbone          : {args.backbone}")
    resolved_field = score_field_used or score_field_options[0]
    print(f"Score field       : {resolved_field}")
    print(f"Total episodes    : {total_eps}")
    print(f"Total candidates  : {len(candidates)}")
    print(f"Baseline SR       : {sr_baseline:.4f}")
    print(f"SR (no S++)       : {sr_no_spp:.4f}")
    print(f"SR (with S++)     : {sr_with:.4f}")
    print(f"Accepted flips    : {accepted}")
    print(f"Bad flips         : {bad}")
    print(f"Bad flip rate     : {bad_rate:.4f} (target <= {alpha})")
    print(f"Chosen threshold  : {threshold:.6f}")

    curve_meta = {
        "dump": args.dump,
        "alpha_target": alpha,
        "min_accepted": min_accepted,
        "score_field": resolved_field,
        "total_candidates": len(candidates),
        "baseline_sr": sr_baseline,
        "sr_no_spp": sr_no_spp,
    }
    curve_path = None
    if args.strict_alpha:
        curve_path = args.curve_out or default_curve_path(args.out)
        write_curve(curve_points, curve_path, curve_meta)
    maybe_plot_curve(
        curve_points,
        args.plot,
        alpha,
        {"bad_rate": bad_rate, "sr": sr_with} if math.isfinite(bad_rate) else None,
        args.backbone,
    )

    output = {
        "threshold": threshold,
        "alpha": alpha,
        "score_field": score_field_requested,
        "score_field_resolved": resolved_field,
        "backbone": args.backbone,
        "baseline_sr": sr_baseline,
        "sr_no_spp": sr_no_spp,
        "sr_with_spp": sr_with,
        "accepted_flips": accepted,
        "total_flip_candidates": len(candidates),
        "bad_flips": bad,
        "bad_flip_rate": bad_rate,
        "min_accepted": min_accepted,
    }
    if curve_path:
        output["curve_file"] = curve_path
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Diagnose how conformal thresholds behave on val_unseen (offline)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from plot_style import set_paper_style

BACKBONE_BASELINE_FIELD = {
    "duet": "duet_baseline_sr",
    "vlnbert": "baseline_sr",
}

SCORE_FIELDS_PRIORITY = ["spp_score", "score_margin", "cvar_margin"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline diagnose S++ thresholds on val_unseen.")
    parser.add_argument("--dump", required=True, help="JSONL dump without S++ (val_unseen).")
    parser.add_argument("--backbone", required=True, choices=sorted(BACKBONE_BASELINE_FIELD.keys()))
    parser.add_argument("--score-field", default="auto", help="Score field override (default: auto)")
    parser.add_argument("--confs", nargs="+", required=True, help="One or more conformal config JSONs.")
    parser.add_argument("--out", type=str, help="Optional JSON output path for diagnostics.")
    parser.add_argument("--to-md", type=str, help="Optional markdown summary path.")
    parser.add_argument("--plot", type=str, help="Optional PNG path for SR/bad-rate plot.")
    return parser.parse_args()


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        raise SystemExit(f"No data loaded from {path}")
    return rows


def _score_fields(requested: str) -> List[str]:
    if not requested or requested.lower() == "auto":
        return SCORE_FIELDS_PRIORITY
    if requested == "score_margin":
        return ["score_margin", "cvar_margin"]
    if requested == "cvar_margin":
        return ["cvar_margin"]
    return [requested]


def build_candidates(
    rows: List[Dict[str, Any]],
    baseline_field: str,
) -> Dict[str, Any]:
    baseline_vals: List[float] = []
    deltas: List[float] = []
    flip_flags: List[int] = []
    flip_good_flags: List[int] = []
    score_maps: List[Dict[str, float]] = []
    for row in rows:
        baseline = float(row.get(baseline_field, row.get("baseline_sr", 0.0)) or 0.0)
        final = float(row.get("final_sr", baseline))
        baseline_vals.append(baseline)
        deltas.append(final - baseline)
        flip_flag = int(row.get("rerank_flip", row.get("flip_used", 0)) or 0)
        flip_flags.append(flip_flag)
        flip_good_flags.append(int(row.get("flip_is_good", 0)))
        score_map: Dict[str, float] = {}
        for field in SCORE_FIELDS_PRIORITY:
            val = row.get(field)
            if val is None or val == "":
                continue
            try:
                score_map[field] = float(val)
            except (TypeError, ValueError):
                continue
        score_maps.append(score_map)
    return {
        "baseline_vals": baseline_vals,
        "deltas": deltas,
        "flip_flags": flip_flags,
        "flip_good": flip_good_flags,
        "score_maps": score_maps,
    }


def _pick_score(score_map: Dict[str, float], field_options: Sequence[str]) -> Optional[float]:
    for name in field_options:
        if name in score_map:
            return score_map[name]
    return None


def _format(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(rows: List[Dict[str, Any]], path: Optional[str]) -> None:
    if not path:
        # print to stdout
        header = ["conf", "alpha", "q", "SR", "ΔSR (base)", "ΔSR (no S++)", "bad_rate", "coverage%", "accepted"]
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in rows:
            print(
                "| "
                + " | ".join(
                    [
                        row.get("conf_path", ""),
                        _format(row.get("alpha")),
                        _format(row.get("threshold")),
                        _format(row.get("sr")),
                        _format(row.get("delta_vs_baseline")),
                        _format(row.get("delta_vs_no_spp")),
                        _format(row.get("bad_rate")),
                        _format(row.get("coverage_pct")),
                        _format(row.get("accepted")),
                    ]
                )
                + " |"
            )
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        header = ["conf", "alpha", "q", "SR", "ΔSR (base)", "ΔSR (no S++)", "bad_rate", "coverage%", "accepted"]
        handle.write("| " + " | ".join(header) + " |\n")
        handle.write("|" + "---|" * len(header) + "\n")
        for row in rows:
            handle.write(
                "| "
                + " | ".join(
                    [
                        row.get("conf_path", ""),
                        _format(row.get("alpha")),
                        _format(row.get("threshold")),
                        _format(row.get("sr")),
                        _format(row.get("delta_vs_baseline")),
                        _format(row.get("delta_vs_no_spp")),
                        _format(row.get("bad_rate")),
                        _format(row.get("coverage_pct")),
                        _format(row.get("accepted")),
                    ]
                )
                + " |\n"
            )


def main() -> None:
    args = parse_args()
    rows = load_rows(args.dump)
    baseline_field = BACKBONE_BASELINE_FIELD[args.backbone]
    data = build_candidates(rows, baseline_field)
    baseline_vals = data["baseline_vals"]
    deltas = data["deltas"]
    flip_flags = data["flip_flags"]
    flip_good = data["flip_good"]
    score_maps = data["score_maps"]

    total_eps = len(rows)
    baseline_sum = sum(baseline_vals)
    sr_baseline = baseline_sum / total_eps
    sr_no_spp = (baseline_sum + sum(deltas)) / total_eps

    results: List[Dict[str, Any]] = []
    for conf_path in args.confs:
        payload = json.load(open(conf_path, "r", encoding="utf-8"))
        threshold = float(payload.get("threshold", 0.0))
        alpha = payload.get("alpha")
        score_field = payload.get("score_field_resolved") or payload.get("score_field") or args.score_field
        field_options = _score_fields(score_field)
        accepted = 0
        bad = 0
        delta_sum = 0.0
        missing_score = 0
        for idx, flag in enumerate(flip_flags):
            if not flag:
                continue
            score = _pick_score(score_maps[idx], field_options)
            if score is None or not math.isfinite(score):
                missing_score += 1
                continue
            if score <= threshold:
                continue
            accepted += 1
            bad += int(not flip_good[idx])
            delta_sum += deltas[idx]

        sr_with = (baseline_sum + delta_sum) / total_eps
        coverage = 100.0 * accepted / total_eps if total_eps else 0.0
        bad_rate = bad / accepted if accepted else 0.0
        result = {
            "conf_path": conf_path,
            "alpha": alpha,
            "threshold": threshold,
            "score_field": field_options[0] if field_options else score_field,
            "sr": sr_with,
            "delta_vs_baseline": sr_with - sr_baseline,
            "delta_vs_no_spp": sr_with - sr_no_spp,
            "accepted": accepted,
            "bad_flips": bad,
            "bad_rate": bad_rate,
            "coverage_pct": coverage,
            "missing_scores": missing_score,
        }
        results.append(result)

    results.sort(key=lambda r: (float("inf") if r.get("alpha") is None else r["alpha"]))

    write_markdown(results, args.to_md)

    if args.plot:
        try:
            import matplotlib.pyplot as plt  # type: ignore
        except ImportError:
            print("[diagnose_unseen_risk] matplotlib not available; skip plotting.")
        else:
            set_paper_style()
            xs = []
            xticks = []
            sr = []
            bad = []
            for row in results:
                alpha_value = row.get("alpha")
                if alpha_value is not None:
                    x_val = float(alpha_value)
                    tick_label = f"α={alpha_value:.2f}"
                else:
                    threshold = row.get("threshold", 0.0)
                    x_val = float(threshold)
                    tick_label = f"q={threshold:.3f}"
                xs.append(x_val)
                xticks.append(tick_label)
                sr.append(row.get("sr", 0.0))
                bad.append(row.get("bad_rate", 0.0))
            fig, ax1 = plt.subplots(figsize=(3.5, 2.4))
            line_sr, = ax1.plot(
                xs,
                sr,
                color="#5B8FF9",
                marker="o",
                linewidth=1.0,
                markersize=3,
                label="SR",
            )
            ax1.set_xlabel("Calibration point")
            ax1.set_ylabel("SR", color="#5B8FF9")
            ax1.tick_params(axis="y", labelcolor="#5B8FF9")
            ax1.tick_params(axis="x", rotation=15)
            ax1.set_xticks(xs)
            ax1.set_xticklabels(xticks)
            ax2 = ax1.twinx()
            line_bad, = ax2.plot(
                xs,
                bad,
                color="#1D3A8A",
                marker="s",
                linewidth=1.0,
                markersize=3,
                linestyle="--",
                label="Bad flip rate",
            )
            ax2.set_ylabel("Bad flip rate", color="#1D3A8A")
            ax2.tick_params(axis="y", labelcolor="#1D3A8A")
            title = f"Diagnostics ({args.backbone}, val_unseen)"
            ax1.set_title(title)
            handles = [line_sr, line_bad]
            labels = [h.get_label() for h in handles]
            ax1.legend(handles, labels, fontsize=7, loc="upper right")
            fig.tight_layout()
            plot_path = Path(args.plot)
            plot_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(plot_path, dpi=300, bbox_inches="tight")
            fig.savefig(plot_path.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)
            print(f"[diagnose_unseen_risk] wrote plot {plot_path}")

    if args.out:
        out_payload = {
            "dump": args.dump,
            "baseline_sr": sr_baseline,
            "sr_no_spp": sr_no_spp,
            "results": results,
            "score_fields_available": SCORE_FIELDS_PRIORITY,
        }
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

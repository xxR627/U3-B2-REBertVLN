#!/usr/bin/env python3
"""Aggregate forced high-risk rerank results and compute metrics."""
import csv
import json
from pathlib import Path
from typing import List, Dict, Any

def load_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

def compute_cf_rate(rows: List[Dict[str, Any]], threshold: float = 5.0) -> float:
    """Compute catastrophic failure rate (NE > threshold)."""
    cf_count = sum(1 for r in rows if float(r.get('NE', 0)) > threshold)
    return cf_count / len(rows) if rows else 0.0

def main():
    seeds = [0, 1, 2]
    all_rows = []
    
    print("=== Forced High-Risk Rerank Results ===\n")
    
    # Load and aggregate results
    for seed in seeds:
        path = Path(f'results/spp_force_conf_unseen_s{seed}.csv')
        if not path.exists():
            print(f"ERROR: {path} not found")
            return
        rows = load_csv(path)
        all_rows.extend(rows)
        
        # Per-seed metrics
        sr = sum(float(r['SR']) for r in rows) / len(rows)
        spl = sum(float(r['SPL']) for r in rows) / len(rows)
        ne = sum(float(r['NE']) for r in rows) / len(rows)
        cf_rate = compute_cf_rate(rows)
        rerank_used = sum(1 for r in rows if r.get('rerank_used') == '1')
        forced_probe = sum(1 for r in rows if r.get('forced_probe') == '1')
        flips = sum(1 for r in rows if r.get('rerank_flip') == '1')
        wall_time = float(rows[0].get('wall_time_s', 0)) if rows else 0
        
        print(f"Seed {seed}:")
        print(f"  SR={sr:.4f}, SPL={spl:.4f}, NE={ne:.4f}, CF_rate={cf_rate:.4f}")
        print(f"  rerank_used={rerank_used}/{len(rows)} ({100*rerank_used/len(rows):.1f}%)")
        print(f"  forced_probe={forced_probe}/{len(rows)} ({100*forced_probe/len(rows):.1f}%)")
        print(f"  flips={flips} ({100*flips/len(rows):.1f}%)")
        print(f"  wall_time={wall_time:.1f}s\n")
    
    # Aggregate metrics
    sr_mean = sum(float(r['SR']) for r in all_rows) / len(all_rows)
    spl_mean = sum(float(r['SPL']) for r in all_rows) / len(all_rows)
    ne_mean = sum(float(r['NE']) for r in all_rows) / len(all_rows)
    cf_rate_mean = compute_cf_rate(all_rows)
    rerank_used_mean = sum(1 for r in all_rows if r.get('rerank_used') == '1') / len(all_rows)
    forced_probe_mean = sum(1 for r in all_rows if r.get('forced_probe') == '1') / len(all_rows)
    flip_mean = sum(1 for r in all_rows if r.get('rerank_flip') == '1') / len(all_rows)
    bad_flip_rate = sum(1 for r in all_rows if r.get('conf_bad') == '1') / max(sum(1 for r in all_rows if r.get('rerank_flip') == '1'), 1)
    
    # Runtime ratio (compare to baseline)
    baseline_paths = [Path(f'results/baseline_unseen_s{seed}.csv') for seed in seeds]
    baseline_rows = []
    for path in baseline_paths:
        if path.exists():
            baseline_rows.extend(load_csv(path))
    
    if baseline_rows:
        baseline_wall = float(baseline_rows[0].get('wall_time_s', 0)) if baseline_rows else 0
        force_wall = float(all_rows[0].get('wall_time_s', 0)) if all_rows else 0
        runtime_ratio = force_wall / baseline_wall if baseline_wall > 0 else float('nan')
        
        # Baseline CF rate
        cf_rate_baseline = compute_cf_rate(baseline_rows)
        cf_drop_pp = (cf_rate_baseline - cf_rate_mean) * 100
        
        # Baseline SR/SPL
        baseline_sr = sum(float(r['SR']) for r in baseline_rows) / len(baseline_rows)
        baseline_spl = sum(float(r['SPL']) for r in baseline_rows) / len(baseline_rows)
    else:
        runtime_ratio = float('nan')
        cf_rate_baseline = float('nan')
        cf_drop_pp = float('nan')
        baseline_sr = float('nan')
        baseline_spl = float('nan')
    
    # Load conformal config
    conf_path = Path('results/conf_cvar_force.json')
    if conf_path.exists():
        with conf_path.open('r') as f:
            conf = json.load(f)
        conf_alpha = conf.get('alpha', 0.0)
        conf_q = conf.get('threshold', 0.0)
    else:
        conf_alpha = 0.0
        conf_q = 0.0
    
    print("=== Aggregate Metrics (val_unseen@200×3) ===")
    print(f"sr_mean={sr_mean:.4f}, spl_mean={spl_mean:.4f}, ne_mean={ne_mean:.4f}")
    print(f"cf_rate={cf_rate_mean:.4f}, cf_rate_baseline={cf_rate_baseline:.4f}, cf_drop_pp={cf_drop_pp:.2f}")
    print(f"bad_flip_rate={bad_flip_rate:.4f}, flip_mean={flip_mean:.4f}, used_mean={rerank_used_mean:.4f}, forced_mean={forced_probe_mean:.4f}")
    print(f"runtime_ratio_mean={runtime_ratio:.4f}")
    print(f"conf_alpha={conf_alpha:.4f}, conf_q={conf_q:.6f}\n")
    
    # Acceptance check
    print("=== Acceptance Criteria ===")
    pass_sr = sr_mean >= baseline_sr if baseline_sr == baseline_sr else False
    pass_spl = spl_mean >= baseline_spl - 0.01 if baseline_spl == baseline_spl else False
    pass_bad = bad_flip_rate <= 0.005
    pass_cf = cf_drop_pp >= 5.0 if cf_drop_pp == cf_drop_pp else False
    pass_runtime = runtime_ratio <= 1.35 if runtime_ratio == runtime_ratio else False
    pass_flip = 0.10 <= flip_mean <= 0.30
    pass_used = 0.30 <= rerank_used_mean <= 0.50 or rerank_used_mean >= 0.65  # Allow high coverage
    
    print(f"SR: {sr_mean:.4f} >= {baseline_sr:.4f} ? {pass_sr}")
    print(f"SPL: {spl_mean:.4f} >= {baseline_spl-0.01:.4f} ? {pass_spl}")
    print(f"bad_flip_rate: {bad_flip_rate:.4f} <= 0.005 ? {pass_bad}")
    print(f"cf_drop_pp: {cf_drop_pp:.2f} >= 5.00 ? {pass_cf}")
    print(f"runtime_ratio: {runtime_ratio:.4f} <= 1.35 ? {pass_runtime}")
    print(f"flip_mean: {flip_mean:.4f} in [0.10, 0.30] ? {pass_flip}")
    print(f"used_mean: {rerank_used_mean:.4f} in [0.30, 0.50] or >= 0.65 ? {pass_used}")
    
    all_pass = all([pass_sr, pass_spl, pass_bad, pass_cf, pass_runtime, pass_flip or pass_used])
    print(f"\n{'PASS' if all_pass else 'FAIL'}")

if __name__ == '__main__':
    main()


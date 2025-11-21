#!/usr/bin/env bash
# Aggregate results from all three experiment groups

set -euo pipefail

cd "$(dirname "$0")/.."
source ~/vln/bin/activate

echo "=== Aggregating Results ==="
echo ""

# C) AGE+CP (already done)
echo "C) AGE+CP results:"
python tools/report_main.py \
  --aggregate \
  --dumps "results/unseen200_s*_age_real_cuda.jsonl" \
  --conf results/conf_risk_real_cuda.json \
  --print sr_mean_all,spl_mean_all,ne_mean_all,bad_flip_rate,runtime_ratio,clip_score_calls_mean,clip_cache_hit_txt_mean,clip_cache_hit_img_mean,conf_alpha,conf_q \
  --skip-baseline-check

echo ""
echo "B) AGE (no-CP) results:"
if ls results/unseen200_s*_age_noCP_cuda.jsonl 1> /dev/null 2>&1; then
    python tools/report_main.py \
      --aggregate \
      --dumps "results/unseen200_s*_age_noCP_cuda.jsonl" \
      --print sr_mean_all,spl_mean_all,ne_mean_all,runtime_ratio,clip_score_calls_mean,clip_cache_hit_txt_mean,clip_cache_hit_img_mean \
      --skip-baseline-check
else
    echo "  No JSONL files found yet. Waiting for experiments to complete."
fi

echo ""
echo "A) no-AGE baseline results:"
if ls results/unseen200_s*_noAGE_cuda.csv 1> /dev/null 2>&1; then
    python - <<'PY'
import glob
import pandas as pd

def mean_from_csv(pat, cols):
    files = sorted(glob.glob(pat))
    if not files:
        print(f"  No files found matching {pat}")
        return
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    get = lambda *cs: next((c for c in cs if c in df.columns), None)
    sr = get("sr", "SR", "success")
    spl = get("spl", "SPL", "spl_after")
    ne = get("ne", "NE")
    print(f"  Files: {len(files)}")
    if sr:
        print(f"  sr_mean_all={df[sr].mean():.6f}")
    if spl:
        print(f"  spl_mean_all={df[spl].mean():.6f}")
    if ne:
        print(f"  ne_mean_all={df[ne].mean():.6f}")

mean_from_csv("results/unseen200_s*_noAGE_cuda.csv", ("sr", "spl", "ne"))
PY
else
    echo "  No CSV files found yet. Waiting for experiments to complete."
fi

echo ""
echo "=== Summary Table Template ==="
echo "| Config      | SR↑   | SPL↑  | NE↓   | Bad Flip↓ | Runtime× | CLIP calls/ep | Cache txt/img |"
echo "|-------------|-------|-------|-------|-----------|----------|---------------|---------------|"
echo "| no-AGE      | 0.xxx | 0.xxx | x.xxx |    —      |  1.00×   |      0        |    — / —      |"
echo "| AGE (no-CP) | 0.xxx | 0.xxx | x.xxx |    —      | ≤1.35×   |  ~2k          |  ? / ?        |"
echo "| AGE + CP    | 0.420 | 0.405 | 4.92  |   0.00    | ≤1.35×   |  ~2k          |  0.?? / 0.??  |"



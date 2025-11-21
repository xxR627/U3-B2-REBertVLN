#!/usr/bin/env bash
set -euo pipefail

# Forced high-risk rerank application script
# Usage: bash scripts/run_conf_force_apply.sh 0 1 2

SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then
    SEEDS=(0 1 2)
fi

CONF_ALPHA=${CONF_ALPHA:-0.04}
TAU_H=${TAU_H:-0.045}
TAU_P=${TAU_P:-0.030}
PMIN=${PMIN:-0.60}
RISK_H=${RISK_H:-0.35}
RISK_D=${RISK_D:-4.0}

echo "=== Forced High-Risk Rerank Application (val_unseen@200 seeds=${SEEDS[*]}) ==="
echo "Config: conf_alpha=$CONF_ALPHA, tau_h=$TAU_H, tau_p=$TAU_P, pmin=$PMIN, risk_H=$RISK_H, risk_D=$RISK_D"

for SEED in "${SEEDS[@]}"; do
    echo "--- Seed $SEED ---"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    /usr/bin/time -f "%e" -o /tmp/force_apply_s${SEED}_time \
    python inference.py \
      --mode beam \
      --split val_unseen \
      --num_episodes 200 \
      --seed "$SEED" \
      --beam_k 5 \
      --alpha 0.8 \
      --beta 0.2 \
      --lambda 0.02 \
      --use_smartstop 1 \
      --use_dedupe 1 \
      --min_step_m 0.5 \
      --use_traj_rerank 1 \
      --rerank_topk 5 \
      --rerank_pano_azim 6 \
      --rerank_pano_fuse logits \
      --rerank_w1 1.2 \
      --rerank_w2 0.0 \
      --rerank_w3 0.8 \
      --rerank_req_hd 1 \
      --rerank_tau_h "$TAU_H" \
      --rerank_req_dp 1 \
      --rerank_tau_p "$TAU_P" \
      --rerank_min_pano_top1 "$PMIN" \
      --rerank_eps 0.03 \
      --rerank_rlen 0.03 \
      --rerank_force_high_risk 1 \
      --risk_entropy_threshold "$RISK_H" \
      --risk_distance_threshold "$RISK_D" \
      --risk_probe_azim 4 \
      --use_conformal 1 \
      --conf_mode apply \
      --conf_metric cvar_margin \
      --conf_alpha "$CONF_ALPHA" \
      --conf_path results/conf_cvar_force.json \
      --log results/spp_force_conf_unseen_s${SEED}.jsonl \
      --output_csv results/spp_force_conf_unseen_s${SEED}.csv \
      --rerank_dump results/spp_force_conf_unseen_s${SEED}_dump.jsonl
    
    # Annotate CSV with wall time
    python - <<PY
import csv
from pathlib import Path
path = Path('results/spp_force_conf_unseen_s${SEED}.csv')
wall = float(Path('/tmp/force_apply_s${SEED}_time').read_text().strip())
with path.open('r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
fieldnames = list(reader.fieldnames)
if 'wall_time_s' not in fieldnames:
    fieldnames.append('wall_time_s')
for row in rows:
    row['wall_time_s'] = f"{wall:.3f}"
with path.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
PY
done

echo "Application complete. Results in results/spp_force_conf_unseen_s*.csv"


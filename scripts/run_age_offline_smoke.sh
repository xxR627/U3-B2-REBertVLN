#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-results/offline_age}"
NUM_EPISODES="${NUM_EPISODES:-5}"
mkdir -p "$OUT_DIR"

COMMON_ARGS=(
  --mode beam
  --split val_seen
  --num_episodes "${NUM_EPISODES}"
  --beam_k 5
  --max_steps 10
  --seed 0
)

echo "[age_offline] running baseline (${NUM_EPISODES} episodes)"
python inference.py \
  "${COMMON_ARGS[@]}" \
  --use_traj_rerank 0 \
  --output_csv "${OUT_DIR}/seen_baseline.csv" \
  --log "${OUT_DIR}/seen_baseline.jsonl"

echo "[age_offline] running AGE deterministic rerank"
python inference.py \
  "${COMMON_ARGS[@]}" \
  --use_traj_rerank 1 \
  --rerank_topk 3 \
  --rerank_pano_azim 4 \
  --rerank_pano_fuse logits \
  --rerank_req_hd 1 \
  --rerank_req_dp 1 \
  --rerank_tau_h 0.05 \
  --rerank_tau_p 0.05 \
  --llm_entropy_src action \
  --age_trigger 1 \
  --age_force_offline 1 \
  --age_clip_backend deterministic \
  --age_clip_views 1 \
  --age_clip_topk 1 \
  --age_eps 0.0 \
  --output_csv "${OUT_DIR}/seen_age.csv" \
  --log "${OUT_DIR}/seen_age.jsonl"

echo "[age_offline] calibrating conformal guard"
python tools/report_main.py \
  --calibrate-conf \
  --dump "${OUT_DIR}/seen_age.jsonl" \
  --metric cvar_margin \
  --alpha 0.20 \
  --conf-out "${OUT_DIR}/conf_age.json"

echo "[age_offline] smoke complete; outputs in ${OUT_DIR}"

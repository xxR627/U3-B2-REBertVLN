#!/usr/bin/env bash
set -euo pipefail

ARGS=()
EXTRA=()
while (($#)); do
  case "$1" in
    --)
      shift
      EXTRA=("$@")
      break
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

SPLIT="${ARGS[0]:-val_seen}"
SEED="${ARGS[1]:-0}"
OUT_PREFIX="${ARGS[2]:-results/spp_calib_seen200}"

ADJUSTED=()
while ((${#EXTRA[@]})); do
  case "${EXTRA[0]:-}" in
    --conf_mode)
      if [ "${EXTRA[1]:-}" = "both" ]; then
        ADJUSTED+=(--conf_mode calibrate)
      else
        ADJUSTED+=(--conf_mode "${EXTRA[1]:-}")
      fi
      EXTRA=("${EXTRA[@]:2}")
      ;;
    --tau_h)
      ADJUSTED+=(--rerank_tau_h "${EXTRA[1]:-}")
      EXTRA=("${EXTRA[@]:2}")
      ;;
    --tau_p)
      ADJUSTED+=(--rerank_tau_p "${EXTRA[1]:-}")
      EXTRA=("${EXTRA[@]:2}")
      ;;
    --rerank_pmin)
      ADJUSTED+=(--rerank_min_pano_top1 "${EXTRA[1]:-}")
      EXTRA=("${EXTRA[@]:2}")
      ;;
    *)
      ADJUSTED+=("${EXTRA[0]}")
      EXTRA=("${EXTRA[@]:1}")
      ;;
  esac
done

python inference.py \
  --mode beam \
  --split "${SPLIT}" \
  --num_episodes 200 \
  --seed "${SEED}" \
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
  --rerank_tau_h 0.04 \
  --rerank_req_dp 1 \
  --rerank_tau_p 0.02 \
  --rerank_min_pano_top1 0.55 \
  --rerank_eps 0.02 \
  --rerank_rlen 0.03 \
  --use_conformal 1 \
  --conf_mode calibrate \
  --conf_metric cvar_margin \
  --conf_alpha 0.10 \
  --conf_path results/conf_cvar.json \
  --log "${OUT_PREFIX}.jsonl" \
  --output_csv "${OUT_PREFIX}.csv" \
  --rerank_dump "${OUT_PREFIX}_dump.jsonl" \
  "${ADJUSTED[@]}"


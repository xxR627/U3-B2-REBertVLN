#!/usr/bin/env bash
set -euo pipefail

SEEDS=()
EXTRA=()
while (($#)); do
  case "$1" in
    --)
      shift
      EXTRA=("$@")
      break
      ;;
    *)
      SEEDS+=("$1")
      shift
      ;;
  esac
done

if [ ${#SEEDS[@]} -eq 0 ]; then
  SEEDS=(0 1 2)
fi

ADJUSTED=()
while ((${#EXTRA[@]})); do
  case "${EXTRA[0]:-}" in
    --conf_mode)
      if [ "${EXTRA[1]:-}" = "both" ]; then
        ADJUSTED+=(--conf_mode apply)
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

for seed in "${SEEDS[@]}"; do
  python inference.py \
    --mode beam \
    --split val_unseen \
    --num_episodes 200 \
    --seed "${seed}" \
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
    --conf_mode apply \
    --conf_metric cvar_margin \
    --conf_alpha 0.10 \
    --conf_path results/conf_cvar.json \
    --log "results/spp_conf_unseen_s${seed}.jsonl" \
    --output_csv "results/spp_conf_unseen_s${seed}.csv" \
    --rerank_dump "results/spp_conf_unseen_s${seed}_dump.jsonl" \
    "${ADJUSTED[@]}"
done

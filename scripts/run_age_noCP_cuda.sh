#!/usr/bin/env bash
set -euo pipefail

source ~/vln/bin/activate

COMMON_ARGS=(
  --mode beam
  --split val_unseen
  --num_episodes 200
  --beam_k 5
  --alpha 0.8
  --use_traj_rerank 1
  --rerank_topk 5
  --rerank_pano_azim 6
  --rerank_pano_fuse logits
  --rerank_req_hd 1
  --rerank_req_dp 1
  --rerank_tau_h 0.05
  --rerank_tau_p 0.05
  --use_llm_planner 1
  --llm_entropy_src plan
  --llm_topk 5
  --llm_temp 1.0
  --age_trigger 1
  --age_norm minmax
  --age_w_int 1.0
  --age_w_ext 1.0
  --age_eps 0.01
  --age_gate_tau_h 0.02
  --age_gate_tau_p 0.02
  --age_clip_backend openclip
  --age_clip_model ViT-B-16
  --age_clip_pretrained openai
  --age_clip_pool topk-mean
  --age_clip_topk 2
  --age_clip_views 8
  --age_device cpu
  --bert_tokenizer_dir external/BEVBert/bert_config/bert-base-uncased
)

for seed in 0 1 2; do
  echo "[AGE no-CP] running seed=${seed}"
  VLN_FORCE_CPU=1 CUDA_VISIBLE_DEVICES="" python inference.py "${COMMON_ARGS[@]}" \
    --seed "$seed" \
    --log "results/unseen200_s${seed}_age_noCP_cuda.jsonl" \
    --output_csv "results/unseen200_s${seed}_age_noCP_cuda.csv"
  echo "[AGE no-CP] seed=${seed} finished"
done

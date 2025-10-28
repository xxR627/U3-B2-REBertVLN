#!/usr/bin/env bash
set -euo pipefail

append_wall_time() {
  local csv_path="$1"
  local wall_time="$2"
  python - <<PY
import csv
from pathlib import Path
path = Path("$csv_path")
wall = float("$wall_time")
with path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
fieldnames = list(reader.fieldnames) if rows else []
if not fieldnames:
    raise SystemExit(f"No rows found in {path}")
if "wall_time_s" not in fieldnames:
    fieldnames.append("wall_time_s")
for row in rows:
    row["wall_time_s"] = wall
with path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
PY
}

run_b2() {
  local split="$1"
  local seed="$2"
  local jsonl="$3"
  local csv="$4"
  local dump="$5"
  shift 5
  local extras=("$@")
  local start=$(date +%s)
  echo "[$(date -Is)] Running B2 split=${split} seed=${seed}"
  python inference.py \
    --mode beam \
    --split "$split" \
    --num_episodes 200 \
    --seed "$seed" \
    --beam_k 5 \
    --alpha 0.8 \
    --beta 0.2 \
    --lambda 0.02 \
    --use_dedupe 1 \
    --min_step_m 0.5 \
    --use_smartstop 1 \
    --p_stop 0.40 \
    --H_hi 1.2 \
    --d_min 0 \
    --use_traj_rerank 1 \
    --rerank_topk 5 \
    --rerank_pano_azim 8 \
    --rerank_pano_fuse logits \
    --rerank_worst entropy \
    --rerank_w1 1.2 \
    --rerank_w2 0.0 \
    --rerank_w3 0.8 \
    --rerank_rlen 0.03 \
    --rerank_scale_from_beam 1 \
    --rerank_eps 0.02 \
    --rerank_use_Hnorm 1 \
    --rerank_req_hd 1 \
    --rerank_tau_h 0.04 \
    --rerank_req_dp 1 \
    --rerank_tau_p 0.02 \
    --rerank_min_pano_top1 0.55 \
    --log "$jsonl" \
    --output_csv "$csv" \
    --rerank_dump "$dump" \
    "${extras[@]}"
  local end=$(date +%s)
  local elapsed=$((end - start))
  append_wall_time "$csv" "$elapsed"
  echo "Completed split=${split} seed=${seed} in ${elapsed}s"
}

run_b2 val_seen 0 results/rerank_seen200_B2.jsonl results/rerank_seen200_B2.csv results/rerank_seen200_B2_dump.jsonl

for seed in 0 1 2; do
  run_b2 val_unseen "$seed" "results/rerank_unseen_B2_s${seed}.jsonl" "results/rerank_unseen_B2_s${seed}.csv" "results/rerank_unseen_B2_s${seed}_dump.jsonl"
done

echo "All B2 runs completed."

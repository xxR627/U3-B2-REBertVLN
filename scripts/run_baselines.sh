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

run_baseline() {
  local split="$1"
  local seed="$2"
  local jsonl="$3"
  local csv="$4"
  shift 4
  local extra=("$@")
  local start=$(date +%s)
  echo "[$(date -Is)] Running baseline split=${split} seed=${seed}"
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
    --log "$jsonl" \
    --output_csv "$csv" \
    "${extra[@]}"
  local end=$(date +%s)
  local elapsed=$((end - start))
  append_wall_time "$csv" "$elapsed"
  echo "Completed split=${split} seed=${seed} in ${elapsed}s"
}

run_baseline val_seen 0 results/baseline_seen200_seed0.jsonl results/baseline_seen200_seed0.csv

for seed in 0 1 2; do
  run_baseline val_unseen "$seed" "results/baseline_unseen_s${seed}.jsonl" "results/baseline_unseen_s${seed}.csv"
done

echo "All baseline runs completed."

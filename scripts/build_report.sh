#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="results/report"
mkdir -p "$OUT_DIR"

python tools/report_main.py \
  --baseline-unseen 'results/baseline_unseen_s*.csv' \
  --b2-unseen 'results/rerank_unseen_B2_s*.csv' \
  --baseline-seen results/baseline_seen200_seed0.csv \
  --b2-seen results/rerank_seen200_B2.csv \
  --baseline-unseen-wall-times 109.7 112.3 114.5 \
  --b2-unseen-wall-times 139.6 139.2 138.6 \
  --baseline-seen-wall-time 122.0 \
  --b2-seen-wall-time 150.7 \
  --out-dir "$OUT_DIR"

python tools/report_cases.py \
  --dump results/rerank_unseen_B2_s0_dump.jsonl \
  --summary-csv results/rerank_unseen_B2_s0.csv \
  --out "$OUT_DIR/cases.md"

python tools/report_figs.py \
  --dump results/rerank_unseen_B2_s0_dump.jsonl \
  --baseline-times 109.7 112.3 114.5 \
  --b2-times 139.6 139.2 138.6 \
  --out-dir "$OUT_DIR"

python - <<PY
from pathlib import Path
out = Path("$OUT_DIR")
print(f"Main table: {out / 'main_table.md'}")
print(f"Cases: {out / 'cases.md'}")
print(f"Figures: {out / 'figs.md'}")
PY

if command -v tree >/dev/null 2>&1; then
  tree "$OUT_DIR"
else
  find "$OUT_DIR" -maxdepth 1 -type f -print
fi

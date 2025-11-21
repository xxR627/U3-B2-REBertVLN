#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[Stage 0] Generating JSON tables..."
python tools/collect_sota_tables.py
python tools/collect_ablation.py
python tools/build_main_results_table.py
python tools/make_cost_table.py --out results/table_cost_r2r.md

echo "[Stage 1] Tuning ReBERT S++ thresholds..."
REBERT_CALIB_DUMP="results/rerank_seen200_B2.jsonl"
declare -a REBERT_ALPHAS=("0.10" "0.15" "0.20")
for alpha in "${REBERT_ALPHAS[@]}"; do
  tag="${alpha/./}"
  python tools/tune_spp_threshold.py \
    --dump "${REBERT_CALIB_DUMP}" \
    --alpha "${alpha}" \
    --backbone vlnbert \
    --score-field spp_score \
    --out "results/conf_rebert_alpha${tag}.json" \
    --curve-out "results/conf_rebert_alpha${tag}_curve.json" \
    --plot "figs/rebert_alpha_seen_a${tag}.png"
done

echo "[Stage 2] Tuning DUET S++ thresholds..."
DUET_CALIB_DUMP="results/duet_rerank_val_seen_wide.jsonl"
declare -a DUET_ALPHAS=("0.10" "0.15" "0.20")
for alpha in "${DUET_ALPHAS[@]}"; do
  tag="${alpha/./}"
  python tools/tune_spp_threshold.py \
    --dump "${DUET_CALIB_DUMP}" \
    --alpha "${alpha}" \
    --backbone duet \
    --score-field spp_score \
    --out "results/conf_duet_alpha${tag}_wide.json" \
    --curve-out "results/conf_duet_alpha${tag}_wide_curve.json" \
    --plot "figs/duet_alpha_seen_wide_a${tag}.png"
done

echo "[Stage 3] Diagnosing S++ on unseen splits..."
python tools/diagnose_unseen_risk.py \
  --dump results/rerank_unseen_B2_loose_s0.jsonl \
  --backbone vlnbert \
  --confs results/conf_rebert_alpha010.json results/conf_rebert_alpha015.json results/conf_rebert_alpha020.json \
  --to-md results/rebert_diag.md \
  --out results/rebert_diag.json \
  --plot figs/rebert_alpha_unseen.png

python tools/diagnose_unseen_risk.py \
  --dump results/duet_rerank_val_unseen_wide.jsonl \
  --backbone duet \
  --confs results/conf_duet_alpha010_wide.json results/conf_duet_alpha015_wide.json results/conf_duet_alpha020_wide.json \
  --to-md results/duet_diag_wide.md \
  --out results/duet_diag_wide.json \
  --plot figs/duet_alpha_unseen_wide.png

echo "[Stage 4] Rendering SOTA bar charts..."
python tools/plot_sota_bars.py --out-dir figs

echo "[Stage 5] Rendering ablation/runtime scatter plots..."
python tools/plot_ablation_runtime.py --out-dir figs

echo "[Stage 6] Rebuilding LaTeX tables..."
python tools/make_latex_tables.py --mode sota --out results/table_sota_vln.tex
python tools/make_latex_tables.py --mode cost --out results/table_cost_r2r.tex
python tools/make_latex_tables.py --mode ablation --out results/table_ablation_duet.tex

echo "[rebuild_all_results] Completed successfully."

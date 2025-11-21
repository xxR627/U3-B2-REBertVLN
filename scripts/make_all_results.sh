#!/usr/bin/env bash
set -euo pipefail

echo "[make_all_results] Collecting SOTA tables..."
python tools/collect_sota_tables.py

echo "[make_all_results] Collecting ablation tables..."
python tools/collect_ablation.py

echo "[make_all_results] Building main combined table..."
python tools/build_main_results_table.py

echo "[make_all_results] Rendering SOTA figures..."
python tools/plot_sota_bars.py --out-dir figs

echo "[make_all_results] Rendering ablation figures..."
python tools/plot_ablation_runtime.py --out-dir figs

echo "[make_all_results] All artifacts generated."
echo "  - Tables: results/rebert_sota_table.*, results/duet_sota_table.*, results/ablation_*.*, results/main_results_table.*"
echo "  - Figures: figs/rebert_*.png, figs/duet_*.png, figs/ablation_*.png"

# Reproducing U3-B2 Results

This project uses the released Recurrent-VLN-BERT checkpoint with the inference stack from this repository. All experiments run inside the `~/vln` Conda environment (Python 3.8, PyTorch with CUDA 11.7, torchvision 0.14). Image features come from `img_features/ResNet-152-places365.tsv` and the Matterport3D simulators inside this repo.

## Steps

1. **Run the baselines (beam + loop removal + smart stop, no rerank):**
   ```bash
   bash scripts/run_baselines.sh
   ```
2. **Run the U3-B2 configuration (trajectory rerank with our best hyper-parameters):**
   ```bash
   bash scripts/run_b2.sh
   ```
3. **Build the report (tables, cases, and figures):**
   ```bash
   bash scripts/build_report.sh
   ```

The scripts emit wall-clock timings per run and annotate each CSV with a `wall_time_s` column so downstream analysis can compute runtime ratios.

## Outputs

Running the three scripts produces:

- `results/baseline_seen200_seed0.{jsonl,csv}` and `results/baseline_unseen_s{0,1,2}.{jsonl,csv}`
- `results/rerank_seen200_B2.{jsonl,csv}` and `results/rerank_unseen_B2_s{0,1,2}.{jsonl,csv}`
- `results/report/` containing `main_table.md`, `main_table.csv`, `main_table.tex`, `cases.md`, `fig_entropy.png`, `fig_delta_p.png`, `fig_runtime.png`, and `figs.md`

The headline comparison is summarized in `results/report/main_table.md`. It shows the beam baseline versus U3-B2 (seen/unseen). On `val_unseen`, U3-B2 improves SR from 0.605 to 0.620 (+1.5 pp) and SPL from 0.587 to 0.600 while preserving NE gains (3.713 → 3.640) with a 1.24× runtime multiplier and 45.5 % trigger rate. On `val_seen`, U3-B2 matches baseline SR (0.685) with comparable SPL/NE.

Qualitative flip cards (`results/report/cases.md`) and figures (`fig_entropy.png`, `fig_delta_p.png`, `fig_runtime.png`) can be dropped directly into the paper.

# Results & Figures Guide

This document lists the tables/figures we already committed to use in the paper and how to regenerate each artifact.

## Core Tables

1. `results/main_results_table.md` / `.json`
   - Data source: `configs/sota_entries.json` (ReBERT + DUET canonical dumps).
   - Command: `python tools/build_main_results_table.py`
   - Metrics: backbone, method, SR/SPL/NE, Runtime×, FlipAcceptPct, BadFlipRate.

2. `results/table_cost_r2r.md`
   - Data source: `results/rebert_sota_table.json`, `results/duet_sota_table.json`, runtime profiles under `results/runtime_profiles/`.
   - Command: `python tools/make_cost_table.py --out results/table_cost_r2r.md`
   - Columns: SR/SPL/NE, bad flip, Flip%, ms/episode, VRAM for ReBERT & DUET.

3. `results/rebert_sota_table.md` / `results/duet_sota_table.md`
   - Command: `python tools/collect_sota_tables.py`
   - Spec: `configs/sota_entries.json`

4. `results/ablation_rebert_modules.md` / `results/ablation_duet_modules.md`
   - Command: `python tools/collect_ablation.py`
   - Spec: `configs/ablation_entries.json`

5. `results/duet_spp_summary.md` and `results/duet_diag_wide.*`
   - Commands: `python tools/summarize_spp_runs.py ...` and `python tools/diagnose_unseen_risk.py ...`
   - Inputs: `results/duet_rerank_val_unseen_spp_wide_a*.jsonl` and conf tables.

6. (New) `results/table_llm_vs_ours.md`
   - Template to add manually. Include columns: Model, SR/SPL (R2R / CE), Params (B), GPU+VRAM, ms/episode, Risk control. Fill ReBERT + S++ numbers immediately (0.620 SR, 3.5 GB, ~765 ms/ep etc). Fill LLM-VLN entries later from papers.

## Figures (PNG in `figs/`)

1. `figs/rebert_sr.png`, `figs/rebert_spl.png`, `figs/duet_sr.png`
   - Command: `python tools/plot_sota_bars.py --out-dir figs`

2. `figs/ablation_duet_runtime_sr.png`, `figs/ablation_duet_flip_sr.png`
   - Command: `python tools/plot_ablation_runtime.py --out-dir figs`

3. Alpha curves:
   - `figs/rebert_alpha_seen.png`, `figs/rebert_alpha_unseen.png`
   - `figs/duet_alpha_seen_wide.png`, `figs/duet_alpha_unseen_wide.png`
   - Command: `python tools/tune_spp_threshold.py --plot ...` & `python tools/diagnose_unseen_risk.py --plot ...`

4. CE (to be added): once CE JSONL ready, run the same scripts with new dumps and put outputs under `paper_assets/final/`.

## Runtime Profiles

- Stored in `results/runtime_profiles/*.json` and raw logs in `logs/runtime_profiles/`.
- To collect: run `tools/summarize_runtime.py` after each eval and update `configs/runtime_profiles.json` accordingly.

## CE Pipeline (future steps)

1. `tools/convert_vlnce_to_rebert_style.py` (new script, see below) will convert VLN-CE JSONL to our standard format.
2. Use existing S++ scripts (`tune_spp_threshold.py`, `apply_spp_threshold.py`, `diagnose_unseen_risk.py`) with CE dumps to generate CE tables/figures.


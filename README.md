# Recurrent VLN-BERT

Code of the **CVPR 2021 Oral** paper:<br>
**A Recurrent Vision-and-Language BERT for Navigation**<br>
[**Yicong Hong**](http://www.yiconghong.me/), [Qi Wu](http://www.qi-wu.me/), [Yuankai Qi](https://sites.google.com/site/yuankiqi/home), [Cristian Rodriguez-Opazo](https://crodriguezo.github.io/), [Stephen Gould](http://users.cecs.anu.edu.au/~sgould/)<br>

[[Paper & Appendices](https://arxiv.org/abs/2011.13922)] [[GitHub](https://github.com/YicongHong/Recurrent-VLN-BERT)]

"*Neo : Are you saying I have to choose whether Trinity lives or dies? The Oracle : No, you've already made the choice. Now you have to understand it.*" --- [The Matrix Reloaded (2003)](https://www.imdb.com/title/tt0234215/).

## Trajectory-Level Auditing Results (U3-B2 / S++)

We extended this repo with the **U3-B2** trajectory reranker plus the **S++** (CVaR + conformal) guard to get a publishable “safety audit + budget control” story. Everything is reproducible via `scripts/run_baselines.sh`, `scripts/run_b2.sh`, and `scripts/run_conf_{calibrate,apply}.sh`. Highlights on **R2R val_unseen (200 episodes, 3 seeds)**:

| Method | SR | SPL | NE | Runtime× | Notes |
| --- | --- | --- | --- | --- | --- |
| Beam baseline | 0.605 | 0.587 | 3.713 | 1.00× | No rerank |
| **U3-B2** | **0.620** | **0.600** | **3.640** | 1.24× | +1.5 pp SR, +1.35 pp SPL |
| **S++ (CVaR+CP)** | 0.605 | 0.585 | 3.699 | ≤1.35× | Bad flips controlled at α=0.10 |

Supporting figures (auto-generated under `results/report/`):

![Entropy drop statistics](results/report/fig_entropy.png)
![Δp distribution](results/report/fig_delta_p.png)
![Runtime budget comparison](results/report/fig_runtime.png)

These plots and tables are ready for your GitHub README as well as paper use (see `results/report/main_table.{md,csv,tex}` and `results/report/cases.md` for qualitative flip cards).

## Test-Time Rerank + S++ Workflow (DUET / ReBERT)

All reliability experiments now run through one pipeline that emits JSONL dumps plus Markdown-ready tables.  
Every log line already contains a unified `spp_score` (a monotone proxy of the CVaR margin), so all tuning scripts “just work” across DUET and ReBERT.

### 0. Environment bootstrap

```bash
cd /home/henry/work/vln/Recurrent-VLN-BERT
source ~/vln/bin/activate
source ~/quick_setup.sh        # optional proxy/env helper
export PYTHONPATH="$PWD:$PWD/Matterport3DSimulator/build"
export LD_LIBRARY_PATH="$PWD/Matterport3DSimulator/build:$LD_LIBRARY_PATH"
python - <<'PY'
import adapters
print("OK_adapters_from", adapters.__file__)
PY
```

### 1. Run val_seen without S++

```bash
python scripts/run_duet_rerank.py \
  --split val_seen \
  --beam 1 \
  --max_steps 35 \
  --num_episodes 0 \
  --seed 0 \
  --duet_builder external.DUET_adapter.build:build_duet \
  --duet_ckpt "$PWD/external/DUET_datasets/trained_models/best_val_unseen" \
  --device cuda \
  --builder_kwargs '{"root_dir":"external/DUET_datasets","split":"val_seen","warm_cache":0}' \
  --rerank_cfg configs/rerank_duet_mid.json \
  --dump_path results/duet_rerank_val_seen_mid.jsonl
```

`configs/rerank_duet_mid.json` is a “mid-aggressive” U3-B2 config (entropy/Δp gates relaxed enough to guarantee flip coverage).  
For ReBERT runs, swap in the corresponding runner/config but keep the same dump/tune/apply pattern.

### 2. Tune S++ thresholds (`tools/tune_spp_threshold.py`)

```bash
for A in 0.05 0.10 0.15 0.20; do
  python tools/tune_spp_threshold.py \
    --dump results/duet_rerank_val_seen_mid.jsonl \
    --alpha $A \
    --backbone duet \
    --score-field spp_score \
    --out results/conf_duet_alpha${A/./}0_mid.json \
    --strict-alpha \
    --curve-out results/conf_duet_alpha${A/./}0_mid_curve.json;
done
```

The tuner automatically falls back through `spp_score → score_margin → cvar_margin`, reports the best SR point with `bad_flip_rate ≤ α`, and (with `--strict-alpha`) saves the entire SR vs bad-rate sweep for plotting / paper figures.

### 3. Apply S++ on val_unseen

```bash
for A in 0.05 0.10 0.15 0.20; do
  python scripts/run_duet_rerank.py \
    --split val_unseen \
    --beam 1 \
    --max_steps 35 \
    --num_episodes 0 \
    --seed 0 \
    --duet_builder external.DUET_adapter.build:build_duet \
    --duet_ckpt "$PWD/external/DUET_datasets/trained_models/best_val_unseen" \
    --device cuda \
    --builder_kwargs '{"root_dir":"external/DUET_datasets","split":"val_unseen","warm_cache":0}' \
    --rerank_cfg configs/rerank_duet_mid.json \
    --use_conformal 1 \
    --conf_alpha $A \
    --conf_table results/conf_duet_alpha${A/./}0_mid.json \
    --dump_path results/duet_rerank_val_unseen_spp_mid_a${A/./}0.jsonl;
done
```

### 4. Aggregate + publish metrics

*Single run*:  
```bash
python tools/report_main.py --aggregate \
  --dumps results/duet_rerank_val_unseen_spp_mid_a010.jsonl \
  --conf results/conf_duet_alpha010_mid.json \
  --to-md results/duet_val_unseen_a010.md
```

*α sweep summary table*:  
```bash
python tools/summarize_spp_runs.py \
  --baseline results/duet_rerank_val_unseen_mid.jsonl \
  --spp-runs results/duet_rerank_val_unseen_spp_mid_a010.jsonl \
               results/duet_rerank_val_unseen_spp_mid_a015.jsonl \
               results/duet_rerank_val_unseen_spp_mid_a020.jsonl \
  --conf results/conf_duet_alpha010_mid.json \
         results/conf_duet_alpha015_mid.json \
         results/conf_duet_alpha020_mid.json \
  --out results/duet_spp_summary.md
```

`tools/report_main.py` (JSONL mode) now prints baseline/spp SR, NE, SPL, OSR, flip coverage, bad flip rate, runtime statistics **and** produces Markdown with `--to-md`.

### 5. Diagnose seen→unseen drift

Use the offline simulator to check how each `q` behaves on val_unseen without re-running expensive decoding:

```bash
python tools/diagnose_unseen_risk.py \
  --dump results/duet_rerank_val_unseen_mid.jsonl \
  --backbone duet \
  --score-field spp_score \
  --confs results/conf_duet_alpha010_mid.json results/conf_duet_alpha015_mid.json \
  --to-md results/duet_diag.md \
  --out results/duet_diag.json
```

This script replays every flip candidate using the stored `spp_score` and reports SR, ΔSR, bad flip rate, coverage, plus how much α is violated on unseen—perfect for “distribution shift” plots in the paper.

## Prerequisites

### Installation

Install the [Matterport3D Simulator](https://github.com/peteanderson80/Matterport3DSimulator). Notice that this code uses the [old version (v0.1)](https://github.com/peteanderson80/Matterport3DSimulator/tree/v0.1) of the simulator, but you can easily change to the latest version which supports batches of agents and it is much more efficient.

Please find the versions of packages in our environment [here](https://github.com/YicongHong/Recurrent-VLN-BERT/blob/main/recurrent-vln-bert.yml).

Install the [Pytorch-Transformers](https://github.com/huggingface/transformers).
In particular, we use [this version](https://github.com/huggingface/transformers/tree/067923d3267325f525f4e46f357360c191ba562e) (same as [OSCAR](https://github.com/microsoft/Oscar)) in our experiments.

### Data Preparation

Please follow the instructions below to prepare the data in directories:

- MP3D navigability graphs: `connectivity`
    - Download the [connectivity maps [23.8MB]](https://github.com/peteanderson80/Matterport3DSimulator/tree/master/connectivity).
- R2R data: `data`
    - Download the [R2R data [5.8MB]](https://github.com/peteanderson80/Matterport3DSimulator/tree/master/tasks/R2R/data).
- Augmented data: `data/prevalent`
    - Download the [collected triplets in PREVALENT [1.5GB]](https://zenodo.org/record/4437864/files/prevalent_aug.json?download=1) (pre-processed for easy use).
- MP3D image features: `img_features`
    - Download the [Scene features [4.2GB]](https://www.dropbox.com/s/85tpa6tc3enl5ud/ResNet-152-places365.zip?dl=1) (ResNet-152-Places365).

### Initial OSCAR and PREVALENT weights

Please refer to [vlnbert_init.py](https://github.com/YicongHong/Recurrent-VLN-BERT/blob/main/r2r_src/vlnbert/vlnbert_init.py) to set up the directories.

- Pre-trained [OSCAR](https://github.com/microsoft/Oscar) weights
    - Download the `base-no-labels` following [this guide](https://github.com/microsoft/Oscar/blob/master/DOWNLOAD.md).
- Pre-trained [PREVALENT](https://github.com/weituo12321/PREVALENT) weights
    - Download the `pytorch_model.bin` from [here](https://drive.google.com/drive/folders/1sW2xVaSaciZiQ7ViKzm_KbrLD_XvOq5y).

### Trained Network Weights

- Recurrent-VLN-BERT: `snap`
    - Download the [trained network weights [2.5GB]](https://zenodo.org/record/4437864/files/snap.zip?download=1) for our OSCAR-based and PREVALENT-based models.

## R2R Navigation

Please read Peter Anderson's VLN paper for the [R2R Navigation task](https://arxiv.org/abs/1711.07280).

### Reproduce Testing Results

To replicate the performance reported in our paper, load the trained network weights and run validation:
```bash
bash run/test_agent.bash
```

You can simply switch between the OSCAR-based and the PREVALENT-based VLN models by changing the arguments `vlnbert` (oscar or prevalent) and `load` (trained model paths).

### Training

#### Navigator

To train the network from scratch, simply run:
```bash
bash run/train_agent.bash
```
The trained Navigator will be saved under `snap/`.

## Citation
If you use or discuss our Recurrent VLN-BERT, please cite our paper:
```
@InProceedings{Hong_2021_CVPR,
    author    = {Hong, Yicong and Wu, Qi and Qi, Yuankai and Rodriguez-Opazo, Cristian and Gould, Stephen},
    title     = {A Recurrent Vision-and-Language BERT for Navigation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2021},
    pages     = {1643-1653}
}
```

## Stop Tuner 使用方法
运行推理阈值调参脚本：
```bash
python tools/stop_tuner.py --infer inference.py
```
默认跳过已有的 CSV/JSONL 输出，若需重跑加上 `--force`：
```bash
python tools/stop_tuner.py --infer inference.py --force
```
脚本依次跑 seen 基线与三组智能停阈值（D/E/F），复用最优阈值再评估 unseen，并汇总到 `results/stop_tuner_summary_<date>.csv`。合格线为：
- seen：`SR ≥ baseline + 0.02`、`SPL ≥ baseline - 0.01`、`heuristic:* ∈ [0.20, 0.50]`、`median(stop_distance) ≤ 3.5`
- unseen（在 seen 通过后评估）：`SR ≥ baseline + 0.01`、`SPL ≥ baseline - 0.01`、`median(stop_distance) ≤ 3.5`

#!/usr/bin/env bash
set -euo pipefail

# Quick runner for DUET → U3-B2/S++ on a small R2R subset.
# Prereq:
#  - export DUET_ROOT=/abs/path/to/duet_datasets_root (must contain R2R/{features,connectivity,annotations})
#  - export DUET_CKPT=/abs/path/to/duet_checkpoint.pth

if [[ -z "${DUET_ROOT:-}" ]]; then
  echo "[ERR] DUET_ROOT not set. export DUET_ROOT=/path/to/duet_datasets" >&2
  exit 1
fi
if [[ -z "${DUET_CKPT:-}" ]]; then
  echo "[ERR] DUET_CKPT not set. export DUET_CKPT=/path/to/duet_ckpt.pth" >&2
  exit 1
fi

# Reuse local Matterport3DSimulator build
export PYTHONPATH="$(pwd)/Matterport3DSimulator/build:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$(pwd)/Matterport3DSimulator/build:${LD_LIBRARY_PATH:-}"

SPLIT=${1:-val_unseen}
EPISODES=${2:-200}
BEAM=${3:-5}

OUT_JSONL="results/duet_rerank_${SPLIT}.jsonl"

python scripts/run_duet_rerank.py \
  --split "${SPLIT}" \
  --duet_builder external.DUET_adapter.build:build_duet \
  --duet_ckpt "${DUET_CKPT}" \
  --beam "${BEAM}" \
  --max_steps 35 \
  --num_episodes "${EPISODES}" \
  --dump_path "${OUT_JSONL}" \
  --builder_kwargs "{\"root_dir\": \"${DUET_ROOT}\", \"split\": \"${SPLIT}\"}"

echo "[done] wrote ${OUT_JSONL}"


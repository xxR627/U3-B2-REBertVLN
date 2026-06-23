"""Regression tests for fallbacks used by offline experiment scripts."""

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _run_with_hash_seed(seed: str) -> str:
    code = """
from adapters.llm_planner_adapter import _DummyLLM, _entropy
from tools.clip_backend import DummySimilarityBackend
_, probs = _DummyLLM().infer('walk to the red chair', topk=5, temperature=1.0)
score = DummySimilarityBackend().score('red chair', [], cache_key='vp0')
print(f\"{_entropy(probs):.12f}|{probs.max():.12f}|{score:.12f}\")
"""
    env = dict(os.environ, PYTHONHASHSEED=seed)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_offline_fallbacks_ignore_python_hash_seed():
    assert _run_with_hash_seed("1") == _run_with_hash_seed("999")

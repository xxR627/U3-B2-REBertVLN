"""
LLM shadow planner adapter used by the AGE trigger.

This module purposefully keeps a thin abstraction so that inference.py can
request token-level entropy statistics without depending directly on any
specific HF APIs.  When a real language model is unavailable, the adapter
falls back to a deterministic dummy that yields reproducible logits.
"""
from __future__ import annotations

import logging
import hashlib
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict

import numpy as np

logger = logging.getLogger(__name__)


class LLMObservation(TypedDict, total=False):
    token_probs: np.ndarray
    top1_prob: float
    text: str
    entropy: float
    backend: str


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    logits_arr = np.asarray(list(logits), dtype=np.float64)
    if logits_arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = logits_arr / temperature
    scaled -= scaled.max()
    probs = np.exp(scaled)
    probs /= probs.sum()
    return probs


def _entropy(probs: np.ndarray) -> float:
    if probs.size == 0:
        return 0.0
    safe = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(safe * np.log(safe)))


def _hash_logits(seed: int, vocab_size: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    logits = rng.normal(loc=0.0, scale=1.0, size=vocab_size).astype(np.float64)
    return logits


@dataclass
class _DummyLLM:
    vocab_size: int = 16
    phrases: Optional[List[str]] = None

    def infer(self, prompt: str, topk: int, temperature: float) -> Tuple[str, np.ndarray]:
        # Python salts ``hash(str)`` per process, which made the advertised
        # deterministic fallback change between otherwise identical runs.
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        key = int.from_bytes(digest[:8], "big") % (2**31 - 1)
        logits = _hash_logits(key, self.vocab_size)
        probs = _softmax(logits, temperature=temperature)
        if self.phrases:
            idx = int(np.argmax(probs[: len(self.phrases)]))
            text = self.phrases[idx]
        else:
            idx = int(np.argmax(probs))
            text = f"token_{idx}"
        return text, probs


class LLMPlannerAdapter:
    """
    Thin wrapper around a HF (or dummy) causal LM that returns per-step entropy.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_new_tokens: int = 8,
    ) -> None:
        self.model_name = model_name or os.environ.get("LLM_PLANNER_MODEL", "sshleifer/tiny-gpt2")
        self.device = device or os.environ.get("LLM_PLANNER_DEVICE", "cpu")
        self.max_new_tokens = max_new_tokens
        self._hf = None
        self._tokenizer = None
        self._dummy = _DummyLLM(
            phrases=["go forward", "turn left", "turn right", "stop", "pass landmark"]
        )
        self._backend = "dummy"
        self._load_backend()

    def _load_backend(self) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            logger.info("[llm] loading %s on %s", self.model_name, self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._hf = AutoModelForCausalLM.from_pretrained(self.model_name)
            self._hf.to(self.device)
            self._backend = "hf"
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[llm] Falling back to dummy planner (%s)", exc)
            self._hf = None
            self._tokenizer = None
            self._backend = "dummy"

    def available(self) -> bool:
        return self._hf is not None and self._tokenizer is not None

    def plan(
        self,
        prompt: str,
        *,
        topk: int = 5,
        temperature: float = 1.0,
    ) -> LLMObservation:
        if not prompt:
            prompt = "observe and plan next step."
        if self.available():
            return self._plan_hf(prompt, topk=topk, temperature=temperature)
        return self._plan_dummy(prompt, topk=topk, temperature=temperature)

    def _plan_dummy(self, prompt: str, *, topk: int, temperature: float) -> LLMObservation:
        text, probs = self._dummy.infer(prompt, topk, temperature)
        entropy = _entropy(probs)
        return {
            "token_probs": probs,
            "top1_prob": float(np.max(probs)),
            "text": text,
            "entropy": entropy,
            "backend": self._backend,
        }

    def _plan_hf(self, prompt: str, *, topk: int, temperature: float) -> LLMObservation:
        assert self._hf is not None and self._tokenizer is not None
        encoded = self._tokenizer(prompt, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with np.errstate(over="ignore"):
            outputs = self._hf(**encoded, output_logits=True, use_cache=True)
        logits = outputs.logits[:, -1, :].detach().cpu().numpy().squeeze()
        probs = _softmax(logits, temperature=temperature)
        top_idx = int(np.argmax(probs[:topk])) if topk > 0 else int(np.argmax(probs))
        token_id = int(np.argsort(-probs)[0])
        text = self._tokenizer.decode([token_id]).strip()
        entropy = _entropy(probs)
        top1_prob = float(np.max(probs))
        return {
            "token_probs": probs[:topk] if topk > 0 else probs,
            "top1_prob": top1_prob,
            "text": text or f"token_{top_idx}",
            "entropy": entropy,
            "backend": self._backend,
        }


def build_adapter(cfg: Optional[Dict[str, str]] = None) -> LLMPlannerAdapter:
    cfg = cfg or {}
    return LLMPlannerAdapter(
        model_name=cfg.get("model"),
        device=cfg.get("device"),
        max_new_tokens=int(cfg.get("max_new_tokens", 8)),
    )


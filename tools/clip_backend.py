"""
Lightweight CLIP/SigLIP similarity backend with deterministic fallbacks.
"""
from __future__ import annotations

import functools
import hashlib
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class _LRUCache(OrderedDict):
    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity

    def get(self, key, default=None):
        if key in self:
            value = super().pop(key)
            super().__setitem__(key, value)
            return value
        return default

    def put(self, key, value) -> None:
        if key in self:
            super().pop(key)
        elif len(self) >= self.capacity:
            self.popitem(last=False)
        super().__setitem__(key, value)


@dataclass
class SimilarityStats:
    score_calls: int = 0
    cache_hit_txt: int = 0
    cache_hit_img: int = 0


class BaseSimilarityBackend:
    name = "base"

    def __init__(self, txt_cache: int = 4096, img_cache: int = 4096) -> None:
        self.text_cache = _LRUCache(txt_cache)
        self.image_cache = _LRUCache(img_cache)
        self.stats = SimilarityStats()

    def available(self) -> bool:
        return False

    def backend_name(self) -> str:
        return self.name

    def clear_caches(self) -> None:
        self.text_cache.clear()
        self.image_cache.clear()

    def encode_text(self, texts: Iterable[str]) -> List[np.ndarray]:
        raise NotImplementedError

    def encode_images(self, images: Iterable[np.ndarray]) -> List[np.ndarray]:
        raise NotImplementedError

    def score(
        self,
        text: str,
        pano_views: List[np.ndarray],
        *,
        pool: str = "max",
        topk: int = 2,
        cache_key: Optional[str] = None,
    ) -> float:
        raise NotImplementedError


class DummySimilarityBackend(BaseSimilarityBackend):
    name = "dummy"

    def available(self) -> bool:
        return True

    def encode_text(self, texts: Iterable[str]) -> List[np.ndarray]:
        return [self._embed_text(text) for text in texts]

    def encode_images(self, images: Iterable[np.ndarray]) -> List[np.ndarray]:
        return [self._embed_image(idx, img) for idx, img in enumerate(images)]

    def _embed_text(self, text: str) -> np.ndarray:
        # Do not use Python's process-randomised hash for experiment inputs.
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big") % (2**31 - 1)
        rng = np.random.RandomState(seed)
        vec = rng.normal(size=512).astype(np.float32)
        return vec

    def _embed_image(self, idx: int, image: np.ndarray) -> np.ndarray:
        seed = int(idx + image.size) % (2**31 - 1)
        rng = np.random.RandomState(seed)
        vec = rng.normal(size=512).astype(np.float32)
        return vec

    def _pool(self, sims: List[float], pool: str, topk: int) -> float:
        if not sims:
            return 0.0
        if pool == "topk-mean":
            k = min(topk, len(sims))
            sims = sorted(sims, reverse=True)[:k]
            return float(sum(sims) / k)
        if pool == "mean":
            return float(sum(sims) / len(sims))
        return max(sims)

    def score(
        self,
        text: str,
        pano_views: List[np.ndarray],
        *,
        pool: str = "max",
        topk: int = 2,
        cache_key: Optional[str] = None,
    ) -> float:
        if cache_key:
            cached = self.text_cache.get((cache_key, text))
        else:
            cached = self.text_cache.get(text)
        if cached is None:
            text_feat = self._embed_text(text)
            if cache_key:
                self.text_cache.put((cache_key, text), text_feat)
            else:
                self.text_cache.put(text, text_feat)
        else:
            text_feat = cached
            self.stats.cache_hit_txt += 1
        img_feats = []
        for idx, view in enumerate(pano_views):
            key = (cache_key, idx)
            cached_img = self.image_cache.get(key)
            if cached_img is None:
                feat = self._embed_image(idx, view)
                self.image_cache.put(key, feat)
            else:
                feat = cached_img
                self.stats.cache_hit_img += 1
            img_feats.append(feat)
        sims = [(_cosine(text_feat, feat) + 1.0) * 0.5 for feat in img_feats]
        score = self._pool(sims, pool, topk)
        self.stats.score_calls += 1
        return score


def _load_openclip(model_name: str, pretrained: str, device: str):
    import open_clip  # type: ignore

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval().to(device)
    return model, tokenizer, preprocess


class CLIPSimilarityBackend(BaseSimilarityBackend):
    name = "openclip"

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "openai",
        device: str = "cpu",
        txt_cache: int = 4096,
        img_cache: int = 4096,
    ) -> None:
        super().__init__(txt_cache, img_cache)
        self.device = device
        self.model_name = model_name
        self.pretrained = pretrained
        self._model = None
        self._tokenizer = None
        self._preprocess = None
        self._load()

    def _load(self) -> None:
        try:
            self._model, self._tokenizer, self._preprocess = _load_openclip(
                self.model_name, self.pretrained, self.device
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[clip] failed to load OpenCLIP (%s)", exc)
            self._model = None

    def available(self) -> bool:
        return self._model is not None

    def _encode_text_single(self, text: str) -> np.ndarray:
        assert self._model is not None and self._tokenizer is not None
        tokens = self._tokenizer([text])
        with np.errstate(over="ignore"):
            feat = self._model.encode_text(tokens.to(self.device))
        vec = feat.detach().cpu().numpy().astype(np.float32)
        vec /= max(np.linalg.norm(vec), 1e-6)
        return vec.squeeze()

    def _encode_image_single(self, image: np.ndarray) -> np.ndarray:
        assert self._model is not None and self._preprocess is not None
        import torch
        from PIL import Image

        if isinstance(image, np.ndarray):
            pil = Image.fromarray(image.astype(np.uint8))
        else:
            pil = image
        tensor = self._preprocess(pil).unsqueeze(0).to(self.device)
        with np.errstate(over="ignore"):
            feat = self._model.encode_image(tensor)
        vec = feat.detach().cpu().numpy().astype(np.float32)
        vec /= max(np.linalg.norm(vec), 1e-6)
        return vec.squeeze()

    def score(
        self,
        text: str,
        pano_views: List[np.ndarray],
        *,
        pool: str = "max",
        topk: int = 2,
        cache_key: Optional[str] = None,
    ) -> float:
        if not self.available():
            raise RuntimeError("OpenCLIP backend unavailable")
        if cache_key:
            cached = self.text_cache.get((cache_key, text))
        else:
            cached = self.text_cache.get(text)
        if cached is None:
            text_feat = self._encode_text_single(text)
            if cache_key:
                self.text_cache.put((cache_key, text), text_feat)
            else:
                self.text_cache.put(text, text_feat)
        else:
            text_feat = cached
            self.stats.cache_hit_txt += 1

        img_feats = []
        for idx, view in enumerate(pano_views):
            key = (cache_key, idx)
            cached_img = self.image_cache.get(key)
            if cached_img is None:
                feat = self._encode_image_single(view)
                self.image_cache.put(key, feat)
            else:
                feat = cached_img
                self.stats.cache_hit_img += 1
            img_feats.append(feat)
        sims = [(_cosine(text_feat, feat) + 1.0) * 0.5 for feat in img_feats]
        score = DummySimilarityBackend._pool(self, sims, pool, topk)  # reuse pooling
        self.stats.score_calls += 1
        return score


def build_backend(
    name: str,
    *,
    force_offline: bool = False,
    **kwargs,
) -> BaseSimilarityBackend:
    name = (name or "deterministic").lower()
    if force_offline:
        name = "deterministic"
    if name in {"openclip", "clip"}:
        backend = CLIPSimilarityBackend(
            model_name=kwargs.get("model_name", "ViT-B-16"),
            pretrained=kwargs.get("pretrained", "openai"),
            device=kwargs.get("device", "cpu"),
        )
        if backend.available():
            return backend
        logger.warning("[clip] OpenCLIP unavailable, falling back to deterministic")
        return DummySimilarityBackend()
    if name in {"dummy", "deterministic"}:
        return DummySimilarityBackend()
    logger.warning("[clip] Unknown backend %s, falling back to dummy", name)
    return DummySimilarityBackend()


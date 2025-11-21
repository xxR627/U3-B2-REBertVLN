#!/usr/bin/env python3
"""
Run DUET inference on a small R2R subset and apply U3-B2 + S++ reranking.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import random
from typing import Any, Dict, Iterable, List

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

from adapters.duet_adapter import run_duet_with_rerank
from inference_adapter import (  # pylint: disable=import-error
    Evaluation,
    R2RBatch,
    SingleTrajectoryEnv,
    args as adapter_args,
    get_tokenizer,
    read_img_features,
)


DEFAULT_RERANK_CFG: Dict[str, Any] = {
    "pano_azim": 6,
    "pano_fuse": "logits",
    "w1": 0.65,
    "w2": 0.20,
    "w3": 0.15,
    "tau_h": 0.05,
    "tau_p": 0.03,
    "require_hd": True,
    "require_dp": True,
    "eps": 0.05,
    "worst_mode": "entropy",
    "worst_mu": 0.0,
    "use_Hnorm": False,
    "scale_from_beam": True,
    "rlen": 0.0,
    "zeta": 0.0,
    "dump_path": "",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DUET + U3-B2/S++ reranking.")
    parser.add_argument("--split", default="val_unseen", help="R2R split to evaluate.")
    parser.add_argument("--beam", type=int, default=5, help="External beam size.")
    parser.add_argument("--max_steps", type=int, default=35, help="Max decode steps.")
    parser.add_argument("--num_episodes", type=int, default=200, help="Number of instructions to evaluate.")
    parser.add_argument("--batch_size", type=int, default=4, help="Instruction batch size sent to DUET.")
    parser.add_argument("--duet_builder", type=str, required=True, help="Module:function that builds the DUET wrapper.")
    parser.add_argument("--duet_ckpt", type=str, required=True, help="Path to DUET checkpoint.")
    parser.add_argument("--device", type=str, default="cuda", help="Device for DUET forward passes.")
    parser.add_argument("--builder_kwargs", type=str, default="", help="Optional JSON string/file with extra DUET builder kwargs.")
    parser.add_argument("--rerank_cfg", type=str, default="", help="Optional JSON file with rerank overrides.")
    parser.add_argument("--use_conformal", type=int, default=0, choices=[0, 1], help="Enable conformal guard (S++).")
    parser.add_argument("--conf_alpha", type=float, default=0.10, help="Target bad-flip-rate alpha.")
    parser.add_argument("--conf_table", type=str, default="", help="Path to conformal threshold JSON.")
    parser.add_argument(
        "--dump_path",
        type=str,
        default="results/duet_rerank_val_unseen.jsonl",
        help="Where to write audit JSONL records.",
    )
    parser.add_argument(
        "--rerank_dump",
        type=str,
        default="",
        help="Optional path for detailed candidate dumps (rerank diagnostics).",
    )
    parser.add_argument("--warm_cache", type=int, default=0, choices=[0, 1], help="If 1, precompute DUET caches (slow but re-usable).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--disable_rerank",
        action="store_true",
        help="When set, skip U3-B2 reranking to produce baseline trajectories.",
    )
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def _load_builder_kwargs(raw: str) -> Dict[str, Any]:
    if not raw:
        return {}
    if os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(raw)


def _load_rerank_cfg(path: str) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_RERANK_CFG)
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            cfg.update(json.load(handle))
    return cfg


def _load_conformal_table(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_env(split: str, seed: int) -> SingleTrajectoryEnv:
    _seed_everything(seed)
    tokenizer = get_tokenizer(adapter_args)
    feature_path = os.path.join("img_features", "ResNet-152-places365.tsv")
    feat_dict = read_img_features(feature_path, test_only=False)
    r2r_env = R2RBatch(feat_dict, batch_size=1, splits=[split], tokenizer=tokenizer)
    evaluator = Evaluation([split], None, tokenizer)
    env = SingleTrajectoryEnv(r2r_env, evaluator, feat_dict, split)
    env.reset_epoch()
    return env


def _load_duet_model(builder_path: str, ckpt: str, device: str, extra_kwargs: Dict[str, Any]) -> Any:
    module_name, func_name = builder_path.split(":")
    builder_mod = importlib.import_module(module_name)
    builder = getattr(builder_mod, func_name)
    try:
        return builder(ckpt_path=ckpt, device=device, **extra_kwargs)
    except TypeError:
        return builder(ckpt=ckpt, device=device, **extra_kwargs)


def _chunk(dataset: List[Dict[str, Any]], batch_size: int) -> Iterable[List[Dict[str, Any]]]:
    for idx in range(0, len(dataset), batch_size):
        yield dataset[idx : idx + batch_size]


def _select_subset(data: List[Dict[str, Any]], limit: int, seed: int) -> List[Dict[str, Any]]:
    if limit <= 0 or limit >= len(data):
        return list(data)
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    picked = indices[:limit]
    picked.sort()
    return [data[idx] for idx in picked]


def main() -> None:
    args = parse_args()
    env = _build_env(args.split, args.seed)
    builder_kwargs = _load_builder_kwargs(args.builder_kwargs)
    builder_kwargs.setdefault("split", args.split)
    builder_kwargs.setdefault("warm_cache", bool(args.warm_cache))
    duet_model = _load_duet_model(args.duet_builder, args.duet_ckpt, args.device, builder_kwargs)
    rerank_cfg = _load_rerank_cfg(args.rerank_cfg)
    rerank_cfg["dump_path"] = args.rerank_dump
    conformal_table = _load_conformal_table(args.conf_table) if args.use_conformal else {}

    runner_cfg = {
        "beam": args.beam,
        "max_steps": args.max_steps,
        "use_rerank": not args.disable_rerank,
        "use_conformal": bool(args.use_conformal),
        "conf_alpha": args.conf_alpha,
        "conformal_table": conformal_table,
        "rerank_cfg": rerank_cfg,
        "dump_path": args.rerank_dump,
    }

    subset = _select_subset(env.r2r_env.data, args.num_episodes, args.seed)
    os.makedirs(os.path.dirname(args.dump_path) or ".", exist_ok=True)
    total_written = 0

    with open(args.dump_path, "w", encoding="utf-8") as sink:
        for batch in _chunk(subset, args.batch_size):
            run_outputs = run_duet_with_rerank(duet_model, env, batch, runner_cfg)
            for result in run_outputs:
                sink.write(json.dumps(result["log_record"]) + "\n")
                total_written += 1

    print(f"[duet] wrote {total_written} audit rows to {args.dump_path}")


if __name__ == "__main__":
    main()

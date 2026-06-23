"""Generic beam-search inference shim for VLN agents."""

from __future__ import annotations

import argparse
import csv
import json
import math
import heapq
import itertools
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch


logger = logging.getLogger(__name__)

STOP_ID = "__STOP__"


def _float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "null", "nan", ""}:
        return None
    return float(value)


def none_or_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("none", "null", "nan", ""):
        return None
    try:
        return float(v)
    except Exception as exc:
        import argparse

        raise argparse.ArgumentTypeError(f"Expect float or 'None', got {v}") from exc

def _softmax(logits: Sequence[float]) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    arr -= np.max(arr)
    exp = np.exp(arr)
    denom = np.sum(exp)
    if denom <= 0:
        return np.ones_like(exp) / exp.size
    return exp / denom

def _entropy(probs: Sequence[float]) -> float:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.clip(arr, 1e-12, None)
    arr = arr / arr.sum() if arr.sum() > 0 else np.ones_like(arr) / len(arr)
    return float(-np.sum(arr * np.log(arr)))


def _normalise_age_values(values: Sequence[float], mode: str) -> List[float]:
    """Normalise AGE entropy values without turning a flat series into noise."""
    clean = [float(value) if math.isfinite(float(value)) else 0.0 for value in values]
    if not clean:
        return []
    if mode == "none":
        return clean
    low, high = min(clean), max(clean)
    if high - low <= 1e-12:
        return [0.0] * len(clean)
    return [(value - low) / (high - low) for value in clean]


def _age_prompt(record: Dict[str, Any]) -> str:
    """Build a small, dependency-free planning prompt from a decoder record."""
    state = record.get("state")
    item = getattr(state, "item", None)
    instruction = ""
    if isinstance(item, dict):
        instructions = item.get("instructions", item.get("instruction", ""))
        if isinstance(instructions, (list, tuple)):
            instruction = str(instructions[0]) if instructions else ""
        else:
            instruction = str(instructions or "")
    viewpoint = getattr(state, "viewpoint", "unknown")
    candidates = ", ".join(map(str, record.get("candidate_ids", [])[:8])) or "unknown"
    return (
        f"Instruction: {instruction}\nViewpoint: {viewpoint}\n"
        f"Candidate actions: {candidates}\nPlan the next move."
    )


def _apply_age_trigger(
    candidates: Sequence[Hypothesis],
    llm_cfg: Optional[Dict[str, Any]],
    age_cfg: Optional[Dict[str, Any]],
) -> None:
    """Annotate candidate trajectories with an AGE-selected probe step.

    AGE is deliberately a *trigger*, not a second trajectory score: it selects
    the most uncertain step for the existing panorama reranker.  This keeps
    the decision surface auditable and avoids silently changing beam scores.
    """
    llm_cfg = llm_cfg or {}
    age_cfg = age_cfg or {}
    enabled = bool(age_cfg.get("enabled", False))
    entropy_source = str(age_cfg.get("entropy_src", "action")).lower()
    adapter = llm_cfg.get("adapter") if entropy_source == "plan" else None
    norm_mode = str(age_cfg.get("norm", "minmax")).lower()
    w_int = float(age_cfg.get("w_int", 1.0))
    w_ext = float(age_cfg.get("w_ext", 1.0))
    eps = float(age_cfg.get("eps", 0.0))
    tau_h = float(age_cfg.get("tau_h", age_cfg.get("gate_tau_h", 0.0)))
    tau_p = float(age_cfg.get("tau_p", age_cfg.get("gate_tau_p", 0.0)))
    clip_backend = age_cfg.get("clip_backend")
    clip_pool = str(age_cfg.get("clip_pool", "max"))
    clip_topk = max(1, int(age_cfg.get("clip_topk", 1)))
    clip_views = max(1, int(age_cfg.get("clip_views", 1)))

    for candidate in candidates:
        records = candidate.step_records
        if not enabled or not records:
            candidate.aux.update(
                {
                    "age_used": 0,
                    "age_value": 0.0,
                    "age_tstar": -1,
                    "_age_need_probe": 0,
                    "llm_entropy_src": "action",
                }
            )
            continue

        raw_entropies: List[float] = []
        plan_texts: List[str] = []
        source_used = "action"
        for record in records:
            action_entropy = float(record.get("entropy", 0.0))
            raw_entropy = action_entropy
            plan_text = ""
            if adapter is not None:
                try:
                    observation = adapter.plan(
                        _age_prompt(record),
                        topk=max(1, int(llm_cfg.get("topk", 5))),
                        temperature=float(llm_cfg.get("temperature", 1.0)),
                    )
                    proposed_entropy = float(observation.get("entropy", action_entropy))
                    if math.isfinite(proposed_entropy):
                        raw_entropy = proposed_entropy
                        source_used = "plan"
                    plan_text = str(observation.get("text", ""))
                except Exception as exc:  # pylint: disable=broad-except
                    logger.warning("[age] planner unavailable; falling back to action entropy (%s)", exc)
                    adapter = None
            record["llm_entropy_raw"] = raw_entropy
            raw_entropies.append(raw_entropy)
            plan_texts.append(plan_text)

        norm_entropies = _normalise_age_values(raw_entropies, norm_mode)
        top1_probs = [min(1.0, max(0.0, float(record.get("p_top1_base", 0.0)))) for record in records]
        risks = [
            w_int * entropy + w_ext * (1.0 - probability)
            for entropy, probability in zip(norm_entropies, top1_probs)
        ]
        tstar = int(np.argmax(risks)) if risks else -1
        entropy_span = max(raw_entropies) - min(raw_entropies) if raw_entropies else 0.0
        top1_span = max(top1_probs) - min(top1_probs) if top1_probs else 0.0
        age_value = float(risks[tstar]) if tstar >= 0 else 0.0
        # The costly visual probe is useful only when at least one uncertainty
        # signal changes meaningfully across the trajectory.
        need_probe = int(
            tstar >= 0
            and age_value >= eps
            and (entropy_span >= tau_h or top1_span >= tau_p)
        )

        for record, entropy_norm, risk in zip(records, norm_entropies, risks):
            record["llm_entropy_norm"] = float(entropy_norm)
            record["age_risk"] = float(risk)

        clip_score = 0.0
        clip_input_available = 0
        if need_probe and clip_backend is not None:
            selected = records[tstar]
            pano_views = selected.get("pano_views")
            if pano_views is None:
                pano_views = getattr(selected.get("state"), "pano_views", [])
            pano_views = list(pano_views or [])[:clip_views]
            clip_input_available = int(bool(pano_views))
            try:
                clip_score = float(
                    clip_backend.score(
                        plan_texts[tstar] or _age_prompt(selected),
                        pano_views,
                        pool=clip_pool,
                        topk=clip_topk,
                        cache_key=str(getattr(selected.get("state"), "viewpoint", tstar)),
                    )
                )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("[age] visual score unavailable; retaining language-only trigger (%s)", exc)
                need_probe = 0

        stats = getattr(clip_backend, "stats", None)
        candidate.aux.update(
            {
                "age_used": int(need_probe),
                "age_value": age_value,
                "age_tstar": tstar,
                "age_h_llm": float(raw_entropies[tstar]) if tstar >= 0 else 0.0,
                "age_s_clip": clip_score,
                "_age_need_probe": int(need_probe),
                "llm_entropy_src": source_used,
                "llm_entropy_norm": float(norm_entropies[tstar]) if tstar >= 0 else 0.0,
                "clip_input_available": clip_input_available,
                "clip_backend": clip_backend.backend_name() if clip_backend is not None else "none",
                "clip_score_calls": int(getattr(stats, "score_calls", 0)),
                "clip_cache_hit_img": int(getattr(stats, "cache_hit_img", 0)),
                "clip_cache_hit_txt": int(getattr(stats, "cache_hit_txt", 0)),
            }
        )


def _get_node_id(state: Any, meta: Optional[Dict[str, Any]] = None) -> Any:
    if meta:
        for key in ("node_id", "viewpoint", "viewpointId"):
            if key in meta:
                return meta[key]
    if isinstance(state, dict):
        for key in ("node_id", "viewpoint", "viewpointId"):
            if key in state:
                return state[key]
    return getattr(state, "node_id", state)


def _candidate_identifier(candidate: Any, idx: int) -> str:
    if isinstance(candidate, dict):
        for key in ("viewpointId", "viewpoint", "node_id", "next_viewpoint", "id"):
            if key in candidate and candidate[key] is not None:
                return str(candidate[key])
    return f"cand_{idx}"


def _candidate_ids_from_state(state: Any) -> List[str]:
    candidates = getattr(state, "candidates", None)
    if not candidates:
        return []
    ids: List[str] = []
    for idx, cand in enumerate(candidates):
        ids.append(_candidate_identifier(cand, idx))
    return ids


@dataclass
class Hypothesis:
    node_path: List[Any]
    action_path: List[int]
    sum_logprob: float
    length: int
    score: float
    state: Any
    path_len: float
    path_entries: List[Dict[str, Any]]
    aux: Dict[str, Any]
    finished: bool
    entropies: List[float] = field(default_factory=list)
    visited: Set[Any] = field(default_factory=set)
    step_records: List[Dict[str, Any]] = field(default_factory=list)


def _dedupe_nodes(
    nodes: Sequence[Any],
    lengths: Sequence[float],
    min_step_m: float,
) -> Tuple[List[Any], List[float], Dict[str, float], List[int]]:
    total_before = float(sum(lengths))
    stack_nodes: List[Any] = []
    stack_lengths: List[float] = []
    stack_indices: List[int] = []
    visited: Dict[Any, int] = {}
    loop_count = 0

    for idx, (node, length) in enumerate(zip(nodes, lengths)):
        if stack_nodes and len(stack_nodes) >= 2 and stack_nodes[-2] == node and length < min_step_m:
            removed_node = stack_nodes.pop()
            stack_lengths.pop()
            stack_indices.pop()
            visited.pop(removed_node, None)
            loop_count += 1
            continue

        if node in visited:
            loop_count += 1
            keep_idx = visited[node]
            removed_nodes = stack_nodes[keep_idx + 1 :]
            for rem in removed_nodes:
                visited.pop(rem, None)
            stack_nodes = stack_nodes[: keep_idx + 1]
            stack_lengths = stack_lengths[: keep_idx + 1]
            stack_indices = stack_indices[: keep_idx + 1]
            continue

        stack_nodes.append(node)
        stack_lengths.append(float(length))
        stack_indices.append(idx)
        visited[node] = len(stack_nodes) - 1

    total_after = float(sum(stack_lengths))
    stats = {
        "length_before": total_before,
        "length_after": total_after,
        "num_loops": loop_count,
    }
    return stack_nodes, stack_lengths, stats, stack_indices


def dedupe_loops(
    path: Sequence[Any],
    min_step_m: float,
    step_lengths: Optional[Sequence[float]] = None,
    *,
    distance_fn: Optional[Callable[[Any, Any], float]] = None,
    enable_zigzag: bool = False,
) -> Tuple[List[Any], List[float], Dict[str, float], List[int]]:
    """Remove loops and short backtracks then return kept indices.

    Args:
        path: list of node identifiers or dict entries containing ``node_id``.
        min_step_m: minimum segment length to keep.
        step_lengths: optional per-node lengths aligned with ``path``.
        distance_fn: callable returning graph distance between two nodes.
        enable_zigzag: when True, collapse A->B->C zigzags if A-C is short.
    """

    if not path:
        return [], [], {"length_before": 0.0, "length_after": 0.0, "num_loops": 0}, []

    is_dict_input = isinstance(path[0], dict)

    def _resolve_node(entry: Any) -> Any:
        if isinstance(entry, dict):
            for key in ("node_id", "viewpoint", "viewpointId"):
                if key in entry:
                    return entry[key]
        return entry

    nodes: List[Any] = [_resolve_node(entry) for entry in path]
    indices: List[int] = list(range(len(nodes)))
    orig_lengths: Optional[List[float]] = None
    if step_lengths is not None:
        orig_lengths = [float(x) for x in step_lengths]
    elif is_dict_input:
        orig_lengths = [float(path[idx].get("step_length", 0.0)) for idx in range(len(path))]

    def _compute_lengths(cur_nodes: Sequence[Any], cur_indices: Sequence[int]) -> List[float]:
        if not cur_nodes:
            return []
        if distance_fn is not None and len(cur_nodes) >= 2:
            lengths = [0.0]
            for i in range(1, len(cur_nodes)):
                dist_val = float(distance_fn(cur_nodes[i - 1], cur_nodes[i]))
                if not math.isfinite(dist_val) and orig_lengths is not None:
                    dist_val = float(orig_lengths[cur_indices[i]])
                lengths.append(dist_val if math.isfinite(dist_val) else 0.0)
            return lengths
        if orig_lengths is not None:
            return [float(orig_lengths[idx]) for idx in cur_indices]
        return [0.0] * len(cur_nodes)

    lengths = _compute_lengths(nodes, indices)
    length_before = float(sum(lengths))
    total_loops = 0

    while True:
        lengths = _compute_lengths(nodes, indices)
        dedup_nodes, dedup_lengths, stats, keep_idx = _dedupe_nodes(nodes, lengths, min_step_m)
        total_loops += stats.get("num_loops", 0)
        if len(dedup_nodes) < len(nodes):
            nodes = dedup_nodes
            indices = [indices[i] for i in keep_idx]
            continue

        if enable_zigzag and len(nodes) >= 3:
            removed = False
            i = 0
            while i + 2 < len(nodes):
                zigzag_condition = False
                edge_prev = float("inf")
                edge_next = float("inf")
                if distance_fn is not None:
                    edge_prev = float(distance_fn(nodes[i], nodes[i + 1]))
                    edge_next = float(distance_fn(nodes[i + 1], nodes[i + 2]))
                if (not math.isfinite(edge_prev) or edge_prev == 0.0) and orig_lengths is not None:
                    edge_prev = float(orig_lengths[indices[i + 1]])
                if (not math.isfinite(edge_next) or edge_next == 0.0) and orig_lengths is not None:
                    edge_next = float(orig_lengths[indices[i + 2]])
                total_leg = 0.0
                if math.isfinite(edge_prev):
                    total_leg += edge_prev
                if math.isfinite(edge_next):
                    total_leg += edge_next

                dist_ac = float("inf")
                if distance_fn is not None:
                    dist_ac = float(distance_fn(nodes[i], nodes[i + 2]))
                if not math.isfinite(dist_ac):
                    dist_ac = total_leg

                detour_extra = total_leg - dist_ac if math.isfinite(dist_ac) else total_leg
                if math.isfinite(dist_ac) and dist_ac < min_step_m:
                    zigzag_condition = True
                if detour_extra > min_step_m:
                    zigzag_condition = True
                if not zigzag_condition:
                    if math.isfinite(edge_prev) and math.isfinite(edge_next) and edge_prev < min_step_m and edge_next < min_step_m:
                        zigzag_condition = True
                if zigzag_condition:
                    total_loops += 1
                    del nodes[i + 1]
                    del indices[i + 1]
                    removed = True
                    # do not increment i to check new triplet after removal
                else:
                    i += 1
            if removed:
                continue

        break

    lengths = _compute_lengths(nodes, indices)
    length_after = float(sum(lengths))
    stats = {
        "length_before": length_before,
        "length_after": length_after,
        "num_loops": total_loops,
    }

    if is_dict_input:
        dedup_entries: List[Dict[str, Any]] = []
        for idx_new, orig_idx in enumerate(indices):
            entry = dict(path[orig_idx])
            entry["step_length"] = lengths[idx_new]
            dedup_entries.append(entry)
        return dedup_entries, lengths, stats, indices

    return nodes, lengths, stats, indices


def _clone_state(env: Any, state: Any) -> Any:
    if hasattr(env, "clone_state"):
        return env.clone_state(state)
    if hasattr(env, "copy_state"):
        return env.copy_state(state)
    if hasattr(state, "copy"):
        try:
            return state.copy()
        except TypeError:
            pass
    return state


def _env_step(env: Any, state: Any, action: int) -> Tuple[Any, Dict[str, Any]]:
    try:
        result = env.step(state, action)
    except TypeError:
        result = env.step(action)
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, {}


def _pose_hash(state: Any) -> int:
    def _get(attr: str, default: Any = None) -> Any:
        if hasattr(state, attr):
            return getattr(state, attr)
        if isinstance(state, dict):
            return state.get(attr, default)
        return default

    parts = [
        str(_get("scan", "")),
        str(_get("viewpoint", _get("node_id", ""))),
        str(round(float(_get("heading", 0.0)), 6)),
        str(round(float(_get("elevation", 0.0)), 6)),
        str(int(_get("step", _get("length", 0)))),
    ]
    return hash("|".join(parts))


def _rng_hash() -> int:
    payload: List[str] = []
    try:
        import random as _random

        py_state = _random.getstate()
        payload.append("py:" + str(py_state[1][:5]))
    except Exception:
        payload.append("py:NA")
    try:
        np_state = np.random.get_state()
        payload.append("np:" + str(np_state[1][:5]))
    except Exception:
        payload.append("np:NA")
    try:
        torch_state = torch.random.get_rng_state()
        payload.append("torch:" + str(torch_state[:5].tolist()))
    except Exception:
        payload.append("torch:NA")
    return hash("|".join(payload))


def _deliberate_two_step(
    env: Any,
    model: Any,
    hyp: Hypothesis,
    probs: np.ndarray,
    stop_idx: int,
    entropy_use: float,
    greedy_default: int,
    *,
    topk: int,
    topm: int,
    beta: float,
    gamma: float,
    mode: str,
    w1: float,
    w2: float,
    w3: float,
    alpha_norm: float,
    horizon: int,
    second_reduce: str = "max",
) -> Dict[str, Any]:
    """Evaluate a 2-step lookahead policy for deliberation.

    Returns diagnostics describing the best candidate, fallback greedy stats,
    and how many first-step branches were skipped by the early-stop check.
    """

    mode = mode.lower()
    horizon_use = max(2, horizon)
    cur_prog = float(hyp.aux.get("progress", 0.0))
    cur_dist = float(hyp.aux.get("dist_success", float("inf")))

    k_cap = max(1, min(int(topk), probs.size))
    k_idx = list(np.argsort(-probs)[:k_cap])
    if cur_dist > 3.0 and stop_idx in k_idx:
        filtered = [a for a in k_idx if a != int(stop_idx)]
        if filtered:
            k_idx = filtered
        else:
            k_idx = [int(greedy_default)]
    greedy_act = int(k_idx[0])

    topm_eff = max(1, int(topm))
    alpha_norm = float(alpha_norm)
    early_stop_count = 0
    reduce_mode = (second_reduce or "max").lower()

    def evaluate_action(action: int, *, force_eval: bool = False) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "score": -float("inf"),
            "skip": False,
            "early_stop": 0,
            "H1": float(entropy_use),
            "H2": float(entropy_use),
            "dprog1": 0.0,
            "dprog2": 0.0,
            "second_action": -1,
        }

        state_first = _clone_state(env, hyp.state)
        state_first, meta_first = _env_step(env, state_first, int(action))
        logits_first, meta_predict_first = model.predict(state_first, apply_dropout=False)
        probs_first = _softmax(logits_first)
        H_first = _entropy(probs_first)
        prog_first = float(getattr(state_first, "progress", meta_first.get("progress", cur_prog)))
        dist_first = float(getattr(state_first, "distance", meta_first.get("distance", cur_dist)))
        dprog_first = prog_first - cur_prog

        info["H1"] = H_first
        info["dprog1"] = dprog_first

        if not force_eval and dprog_first < 0.0 and (H_first - entropy_use) > 0.1:
            info["skip"] = True
            info["early_stop"] = 1
            return info

        stop_idx_next = int(meta_predict_first.get("stop_idx", probs_first.size - 1)) if isinstance(meta_predict_first, dict) else probs_first.size - 1
        second_cap = max(1, min(topm_eff, probs_first.size))
        second_idx = list(np.argsort(-probs_first)[:second_cap])
        if dist_first > 3.5 and stop_idx_next in second_idx and len(second_idx) > 1:
            second_idx = [a for a in second_idx if a != int(stop_idx_next)]
            if not second_idx:
                second_idx = [int(stop_idx_next)]

        best_local: Optional[Dict[str, Any]] = None
        logp_first = math.log(max(float(probs[int(action)]), 1e-12))
        norm_len = max(1.0, float(hyp.length + horizon_use))
        norm_denom = norm_len ** alpha_norm if alpha_norm != 0.0 else 1.0
        cand_stats: List[Dict[str, Any]] = []
        for second in second_idx:
            second = int(second)
            state_second = _clone_state(env, state_first)
            state_second, meta_second = _env_step(env, state_second, second)
            logits_second, _ = model.predict(state_second, apply_dropout=False)
            probs_second = _softmax(logits_second)
            H_second = _entropy(probs_second)
            prog_second = float(getattr(state_second, "progress", meta_second.get("progress", prog_first)))
            dprog_second = prog_second - cur_prog
            logp_second = math.log(max(float(probs_first[int(second)]), 1e-12))
            p_top1_next = float(np.max(probs_second)) if probs_second.size else 0.0

            if mode == "f1":
                score_val = (1.0 - H_second) + beta * dprog_second
            elif mode == "f2":
                score_val = ((logp_first + logp_second) / norm_denom) + beta * dprog_second + gamma * (1.0 - H_second)
            else:
                score_val = w1 * (1.0 - H_second) + w2 * dprog_second + w3 * p_top1_next

            if not math.isfinite(score_val):
                continue

            cand_stats.append({
                "second_action": second,
                "score": score_val,
                "H2": H_second,
                "dprog2": dprog_second,
                "p_top1_next": p_top1_next,
                "logp_second": logp_second,
            })

            if reduce_mode == "max" and (best_local is None or score_val > best_local["score"]):
                best_local = {
                    "score": score_val,
                    "H2": H_second,
                    "dprog2": dprog_second,
                    "second_action": second,
                    "p_top1_next": p_top1_next,
                }

        if not cand_stats:
            info["skip"] = True
            return info

        if reduce_mode == "expect":
            weights = np.array([max(float(probs_first[int(stat["second_action"])]), 1e-9) for stat in cand_stats], dtype=np.float64)
            total_w = float(np.sum(weights))
            if total_w <= 0:
                weights = np.ones(len(cand_stats), dtype=np.float64)
                total_w = float(len(cand_stats))
            weights /= total_w
            H_second = float(np.sum(weights * np.array([stat["H2"] for stat in cand_stats], dtype=np.float64)))
            dprog_second = float(np.sum(weights * np.array([stat["dprog2"] for stat in cand_stats], dtype=np.float64)))
            if mode == "f2":
                log_terms = np.array([stat["logp_second"] for stat in cand_stats], dtype=np.float64)
                logp_second = float(np.log(np.sum(np.exp(log_terms))) - math.log(len(log_terms)))
                score_val = ((logp_first + logp_second) / norm_denom) + beta * dprog_second + gamma * (1.0 - H_second)
            else:
                score_val = float(np.sum(weights * np.array([stat["score"] for stat in cand_stats], dtype=np.float64)))
            second_choice = int(cand_stats[int(np.argmax(weights))]["second_action"])
            best_local = {
                "score": score_val,
                "H2": H_second,
                "dprog2": dprog_second,
                "second_action": second_choice,
            }

        if best_local is None:
            info["skip"] = True
            return info

        info.update(best_local)
        return info

    per_action: Dict[int, Dict[str, Any]] = {}
    best_action: Optional[int] = None
    best_info: Optional[Dict[str, Any]] = None
    best_score = -float("inf")

    for act in k_idx:
        result = evaluate_action(int(act), force_eval=(int(act) == greedy_act))
        per_action[int(act)] = result
        if result.get("early_stop"):
            early_stop_count += 1
        if result.get("skip"):
            continue
        score_val = float(result.get("score", -float("inf")))
        if best_info is None or score_val > best_score:
            best_score = score_val
            best_action = int(act)
            best_info = result

    greedy_info = per_action.get(greedy_act)
    if greedy_info is None or greedy_info.get("skip"):
        greedy_info = evaluate_action(greedy_act, force_eval=True)
        per_action[greedy_act] = greedy_info

    greedy_score = float(greedy_info.get("score", -float("inf")))
    if best_info is None:
        best_info = greedy_info
        best_action = greedy_act
        best_score = greedy_score

    return {
        "horizon": horizon_use,
        "topk": len(k_idx),
        "topm": topm_eff,
        "k_idx": k_idx,
        "best_action": best_action,
        "best_score": best_score,
        "best_info": best_info,
        "greedy_action": greedy_act,
        "greedy_score": greedy_score,
        "greedy_info": greedy_info,
        "early_stop_count": early_stop_count,
    }


def _wrap_heading(angle: float) -> float:
    twopi = math.pi * 2.0
    return float((angle + twopi) % twopi)


def _angle_feature_vec(heading: float, elevation: float, dim: int) -> np.ndarray:
    base = [math.sin(heading), math.cos(heading), math.sin(elevation), math.cos(elevation)]
    reps = max(1, int(math.ceil(dim / 4)))
    vec = np.array(base * reps, dtype=np.float32)[:dim]
    return vec


def _panorama_indices(view_index: int, azim: int) -> List[int]:
    if azim <= 1:
        return [int(view_index)]
    base_block = int(view_index // 12)
    base_pos = int(view_index % 12)
    step = max(1, 12 // azim)
    positions = []
    for i in range(azim):
        offset = (base_pos + i * step) % 12
        positions.append(base_block * 12 + offset)
    return sorted(set(positions))


def _deliberate_panorama(
    env: Any,
    model: Any,
    state: Any,
    *,
    progress: float,
    dist_success: float,
    azim: int,
    fuse_mode: str,
    w1: float,
    w2: float,
    w3: float,
    allow_stop_distance: float = 3.5,
    base_probs: Optional[np.ndarray] = None,
    base_logits: Optional[np.ndarray] = None,
    base_ids: Optional[Sequence[str]] = None,
    stop_idx: Optional[int] = None,
    entropy_use: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    feature_store = getattr(env, "feature_store", None)
    r2r_env = getattr(env, "r2r_env", None)
    if feature_store is None or r2r_env is None:
        return None
    if base_probs is None or base_logits is None:
        return None
    base_probs = np.asarray(base_probs, dtype=np.float64)
    base_logits = np.asarray(base_logits, dtype=np.float64)
    base_ids = list(base_ids or _candidate_ids_from_state(state))
    scan = getattr(state, "scan", None)
    viewpoint = getattr(state, "viewpoint", getattr(state, "node_id", None))
    if scan is None or viewpoint is None:
        return None
    long_id = f"{scan}_{viewpoint}"
    if long_id not in feature_store:
        return None
    view_features = feature_store[long_id]
    base_view = int(getattr(state, "view_index", 0))
    cur_prog = float(progress)

    if stop_idx is None or entropy_use is None:
        logits, meta_base = model.predict(state, apply_dropout=False)
        base_logits = np.asarray(logits, dtype=np.float64)
        base_probs = _softmax(base_logits)
        stop_idx = int(meta_base.get("stop_idx", base_probs.size - 1))
        entropy_use = _entropy(base_probs)
    stop_idx = max(0, min(int(stop_idx), base_probs.shape[0] - 1))

    indices = _panorama_indices(base_view, max(1, azim))
    if not indices:
        indices = [base_view]
    progresses: List[float] = []
    per_view_counts: List[int] = []
    view_snapshots: List[Dict[str, Any]] = []
    for idx in indices:
        pan_state = _clone_state(env, state)
        pan_state.view_index = int(idx)
        base_pos = base_view % 12
        target_pos = idx % 12
        delta = (target_pos - base_pos) * (math.pi / 6.0)
        pan_state.heading = _wrap_heading(getattr(pan_state, "heading", 0.0) + delta)
        elev = float(getattr(pan_state, "elevation", 0.0))
        dim = 128
        if getattr(pan_state, "action_feat", None) is not None:
            try:
                dim = int(np.asarray(pan_state.action_feat).shape[-1])
            except Exception:
                dim = 128
        pan_state.action_feat = _angle_feature_vec(pan_state.heading, elev, dim)
        pan_state.candidates = r2r_env.make_candidate(view_features, scan, viewpoint, int(idx))
        logits_next, meta = model.predict(pan_state, apply_dropout=False)
        logits_arr = np.asarray(logits_next, dtype=np.float64)
        probs_next = _softmax(logits_arr)
        progresses.append(float(meta.get("progress", cur_prog)))
        pano_candidates = getattr(pan_state, "candidates", []) or []
        candidate_ids_view = [_candidate_identifier(c, j) for j, c in enumerate(pano_candidates)]
        per_view_counts.append(len(candidate_ids_view))
        view_snapshots.append(
            {
                "logits": logits_arr,
                "candidate_ids": candidate_ids_view,
                "stop_idx": len(pano_candidates),
            }
        )

    if not view_snapshots:
        return None

    base_len = len(base_ids)
    num_actions = base_len + 1
    if base_probs.shape[0] != num_actions or base_logits.shape[0] != num_actions:
        return None

    base_id_to_idx = {cid: idx for idx, cid in enumerate(base_ids)}
    stop_idx_aligned = base_len
    sum_logits = np.zeros(num_actions, dtype=np.float64)
    hit_counts = np.zeros(num_actions, dtype=np.int32)
    pano_valid_ids: Set[str] = set()

    for snapshot in view_snapshots:
        aligned = np.full(num_actions, np.nan, dtype=np.float64)
        logits_next = snapshot["logits"]
        for j, cid in enumerate(snapshot["candidate_ids"]):
            base_idx = base_id_to_idx.get(cid)
            if base_idx is not None and j < logits_next.shape[0]:
                aligned[base_idx] = logits_next[j]
                pano_valid_ids.add(cid)
        stop_idx_view = min(snapshot["stop_idx"], logits_next.shape[0] - 1)
        if stop_idx_view >= 0:
            aligned[stop_idx_aligned] = logits_next[stop_idx_view]
        mask = np.isfinite(aligned)
        if mask.any():
            sum_logits[mask] += aligned[mask]
            hit_counts[mask] += 1

    valid_mask = hit_counts > 0
    pano_nan = 0
    if not valid_mask.any():
        pano_nan = 1
        fused_probs = np.array(base_probs, copy=True)
    else:
        fused_logits = np.full(num_actions, np.nan, dtype=np.float64)
        fused_logits[valid_mask] = sum_logits[valid_mask] / hit_counts[valid_mask]
        fused_logits[~np.isfinite(fused_logits)] = base_logits[~np.isfinite(fused_logits)]
        if not np.all(np.isfinite(fused_logits)):
            pano_nan = 1
            fused_probs = np.array(base_probs, copy=True)
        else:
            shift = fused_logits - np.max(fused_logits)
            exp_logits = np.exp(shift)
            denom = exp_logits.sum()
            if not math.isfinite(denom) or denom <= 0.0:
                pano_nan = 1
                fused_probs = np.array(base_probs, copy=True)
            else:
                fused_probs = exp_logits / denom

    cur_dist = float(dist_success)
    if not math.isfinite(cur_dist):
        cur_dist = float("inf")
    allow_stop = cur_dist <= allow_stop_distance
    if not allow_stop and 0 <= stop_idx < fused_probs.size:
        fused_probs = fused_probs.copy()
        fused_probs[stop_idx] = 0.0
        total = fused_probs.sum()
        if total <= 0 or not math.isfinite(total):
            pano_nan = 1
            fused_probs = np.array(base_probs, copy=True)
        else:
            fused_probs /= total

    H_pano = _entropy(fused_probs)
    prog_pano = float(np.mean(progresses)) if progresses else cur_prog
    delta_prog = prog_pano - cur_prog
    p_top1 = float(np.max(fused_probs)) if fused_probs.size else 0.0
    stop_prob = float(fused_probs[stop_idx]) if 0 <= stop_idx < fused_probs.size else 0.0
    pano_score = w1 * (1.0 - H_pano) + w2 * delta_prog + w3 * p_top1
    stop_bonus = float(globals().get("_ARGS_DELIB_STOP_BONUS", 0.0))
    if stop_bonus > 0.0 and allow_stop:
        pano_score += stop_bonus * stop_prob
    p_top1_g = float(np.max(base_probs)) if base_probs.size else 0.0
    greedy_score = w1 * (1.0 - float(entropy_use)) + w2 * 0.0 + w3 * p_top1_g
    pano_sum = float(np.sum(fused_probs)) if fused_probs.size else 0.0
    base_ids_list = list(base_ids)
    pano_valid_ratio = len(pano_valid_ids) / float(max(1, len(base_ids_list)))

    return {
        "best_action": int(np.argmax(fused_probs)),
        "best_score": pano_score,
        "greedy_score": greedy_score,
        "entropy": H_pano,
        "delta_progress": delta_prog,
        "k": len(indices),
        "probs": fused_probs,
        "stop_prob": stop_prob,
        "pano_nan": int(pano_nan),
        "base_ids": base_ids_list,
        "pano_valid_ids": sorted(pano_valid_ids),
        "id_intersection_ratio": pano_valid_ratio,
        "per_view_num_cands": per_view_counts,
        "sum_fused": pano_sum,
        "p_top1_base": p_top1_g,
        "p_top1_pano": p_top1,
        "num_actions": num_actions,
    }


def _collect_top_candidates(finished: List[Hypothesis], beam_heap: List[Tuple[float, int, Hypothesis]], topk: int) -> List[Hypothesis]:
    pool: List[Hypothesis] = list(finished)
    pool.extend(entry[2] for entry in beam_heap)
    unique: List[Hypothesis] = []
    seen: Set[int] = set()
    for hyp in pool:
        hid = id(hyp)
        if hid in seen:
            continue
        seen.add(hid)
        unique.append(hyp)
    unique.sort(key=lambda h: h.score, reverse=True)
    return unique[: topk or 1]


def _select_worst_step(step_records: List[Dict[str, Any]], mode: str, mu: float) -> Tuple[Optional[Dict[str, Any]], int]:
    if not step_records:
        return None, -1
    if mode == "entropy_stopmix":
        def key(rec):
            return float(rec.get("entropy", 0.0)) - mu * float(rec.get("stop_prob", 0.0))
    else:
        def key(rec):
            return float(rec.get("entropy", 0.0))
    idx = max(range(len(step_records)), key=lambda i: key(step_records[i]))
    return step_records[idx], idx


def _pano_probe_at_step(
    model: Any,
    env: Any,
    record: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    state = record.get("state")
    if state is None:
        return None
    logits, meta = model.predict(state, apply_dropout=False)
    base_probs = _softmax(logits)
    stop_idx = int(meta.get("stop_idx", base_probs.size - 1))
    entropy_use = float(record.get("entropy", _entropy(base_probs)))
    progress = float(record.get("progress", 0.0))
    dist_success = float(record.get("dist_success", float("inf")))
    pano = _deliberate_panorama(
        env,
        model,
        state,
        progress=progress,
        dist_success=dist_success,
        azim=cfg["pano_azim"],
        fuse_mode=cfg["pano_fuse"],
        w1=cfg["w1"],
        w2=cfg["w2"],
        w3=cfg["w3"],
        base_probs=base_probs,
        base_logits=logits,
        base_ids=record.get("candidate_ids") or _candidate_ids_from_state(state),
        stop_idx=stop_idx,
        entropy_use=entropy_use,
    )
    if pano is None:
        return None
    pano["H_before"] = entropy_use
    pano["progress_at_step"] = progress
    pano["num_actions"] = int(base_probs.size)
    return pano


def rerank_with_pano(
    model: Any,
    env: Any,
    candidates: List[Hypothesis],
    cfg: Dict[str, Any],
) -> Tuple[Hypothesis, Dict[str, Any], List[Dict[str, Any]]]:
    age_cfg = cfg.get("age") or {}
    if age_cfg.get("enabled"):
        _apply_age_trigger(candidates, cfg.get("llm"), age_cfg)
    conformal_cfg = cfg.get("conformal") or {}
    conf_enabled = bool(conformal_cfg.get("enabled"))
    conf_mode = str(conformal_cfg.get("mode", "calibrate"))
    conf_metric = str(conformal_cfg.get("metric", "cvar_margin"))
    conf_alpha = float(conformal_cfg.get("alpha", 0.0) or 0.0)
    conf_threshold = conformal_cfg.get("threshold")
    conf_buffer = conformal_cfg.get("buffer")
    beam_scores = [cand.score for cand in candidates]
    if not beam_scores:
        return candidates[0], {}, []
    mean = float(np.mean(beam_scores))
    std = float(np.std(beam_scores))
    scale_C = 1.0
    if cfg.get("scale_from_beam"):
        scale_C = max(abs(mean), 1.0)
    start_time = time.perf_counter()
    scored: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        age_idx = int(cand.aux.get("age_tstar", -1))
        if cand.aux.get("_age_need_probe") and 0 <= age_idx < len(cand.step_records):
            record, worst_idx = cand.step_records[age_idx], age_idx
        else:
            record, worst_idx = _select_worst_step(
                cand.step_records, cfg.get("worst_mode", "entropy"), cfg.get("worst_mu", 0.0)
            )
        pano_diag = _pano_probe_at_step(model, env, record or {}, cfg) if record else None
        use_Hnorm = bool(cfg.get("use_Hnorm"))
        base_top1 = float(record.get("p_top1_base", 0.0)) if record else 0.0
        if pano_diag is None:
            H_before = float(record.get("entropy", 0.0)) if record else 0.0
            H_pano = H_before
            delta_prog = 0.0
            p_top1 = base_top1
            stop_prob = 0.0
            num_actions = int(record.get("num_actions", 0)) if record else 0
            pano_nan = 1
            pano_sum = 0.0
            pano_valid_ids = []
            pano_base_ids = list(record.get("candidate_ids", [])) if record else []
            pano_intersection = 0.0
            per_view_counts = []
            p_top1_base_diag = base_top1
        else:
            H_before = float(pano_diag.get("H_before", 0.0))
            H_pano = float(pano_diag.get("entropy", 0.0))
            delta_prog = float(pano_diag.get("delta_progress", 0.0))
            p_top1 = float(pano_diag.get("p_top1", 0.0))
            stop_prob = float(pano_diag.get("stop_prob", 0.0))
            num_actions = int(pano_diag.get("num_actions", 0))
            pano_nan = int(pano_diag.get("pano_nan", 0))
            pano_sum = float(pano_diag.get("sum_fused", 0.0))
            pano_valid_ids = list(pano_diag.get("pano_valid_ids", []))
            pano_base_ids = list(pano_diag.get("base_ids", []))
            pano_intersection = float(pano_diag.get("id_intersection_ratio", 0.0))
            per_view_counts = list(pano_diag.get("per_view_num_cands", []))
            p_top1_base_diag = float(pano_diag.get("p_top1_base", base_top1))
            p_top1 = float(pano_diag.get("p_top1_pano", p_top1))

        norm_base = max(float(math.log(max(num_actions, 2))), 1e-6)
        H_norm_before = H_before / norm_base if use_Hnorm else H_before
        H_norm_pano = H_pano / norm_base if use_Hnorm else H_pano
        H_norm_before = min(1.0, max(0.0, H_norm_before))
        H_norm_pano = min(1.0, max(0.0, H_norm_pano))
        H_term = 1.0 - H_norm_pano if use_Hnorm else 1.0 - H_pano
        H_term = min(1.0, max(0.0, H_term))

        entropy_drop = H_norm_before - H_norm_pano if use_Hnorm else H_before - H_pano
        delta_p_top1 = p_top1 - base_top1
        eligible = True
        if cfg.get("require_hd") and entropy_drop < cfg.get("tau_h", 0.0):
            eligible = False
        if cfg.get("require_dp"):
            min_pano_top1 = float(cfg.get("min_pano_top1", 0.0))
            if delta_p_top1 < cfg.get("tau_p", 0.0) or p_top1 < min_pano_top1:
                eligible = False

        reward = cfg["w1"] * H_term + cfg["w2"] * delta_prog + cfg["w3"] * p_top1
        length_penalty = 0.0
        if cfg.get("rlen", 0.0) != 0.0:
            shortest_est = float(cand.aux.get("shortest_est", cand.path_len))
            denom = max(shortest_est, 1e-6)
            length_penalty = cfg["rlen"] * (-cand.path_len / denom)
        stop_bonus = cfg.get("zeta", 0.0) * stop_prob
        if not eligible:
            S_final = float("-inf")
        else:
            S_final = cand.score + scale_C * reward + length_penalty + stop_bonus
        scored.append(
            {
                "idx": idx,
                "S_beam": cand.score,
                "S_final": S_final,
                "worst_step": int(record.get("step_index", idx)) if record else -1,
                "H_before": H_before,
                "H_pano": H_pano,
                "delta_progress": delta_prog,
                "p_top1": p_top1,
                "delta_p_top1": delta_p_top1,
                "entropy_drop": entropy_drop,
                "reward": reward,
                "length_penalty": length_penalty,
                "stop_bonus": stop_bonus,
                "eligible": int(eligible),
                "pano_nan": pano_nan,
                "pano_sum": pano_sum,
                "base_ids": pano_base_ids,
                "pano_valid_ids": pano_valid_ids,
                "id_intersection_ratio": pano_intersection,
                "per_view_num_cands": per_view_counts,
                "p_top1_base": p_top1_base_diag,
                "p_top1_pano": p_top1,
            }
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    scored_sorted = sorted(scored, key=lambda x: x["S_final"], reverse=True)
    baseline_idx = 0
    if not scored_sorted or np.isneginf(scored_sorted[0]["S_final"]):
        fallback = candidates[0]
        rerank_info = {
            "rerank_used": 0,
            "rerank_topk": len(candidates),
            "rerank_worst_step": -1,
            "rerank_H_before": 0.0,
            "rerank_H_pano": 0.0,
            "rerank_dprogress": 0.0,
            "rerank_p_top1": 0.0,
            "rerank_S_beam_top1": float(fallback.score),
            "rerank_S_final_top1": float(fallback.score),
            "rerank_chosen_idx": 0,
            "rerank_eps_guard_hit": 0,
            "rerank_beam_score_mean": mean,
            "rerank_beam_score_std": std,
            "rerank_scale_C": scale_C,
            "rerank_flip": 0,
            "rerank_time_ms": elapsed_ms,
            "flip_attempted": 0,
            "cvar_margin": 0.0,
            "score_margin": 0.0,
            "spp_score": 0.0,
            "conf_threshold": float(conf_threshold or 0.0),
            "conf_alpha": conf_alpha,
            "conf_mode": conf_mode,
            "conf_metric": conf_metric,
            "conf_pass": 1,
        }
        return fallback, rerank_info, scored

    chosen = scored_sorted[0]
    eps_guard = 0
    if cfg.get("eps", 0.0) > 0.0 and len(scored_sorted) > 1:
        if (scored_sorted[0]["S_final"] - scored_sorted[1]["S_final"]) < cfg["eps"]:
            eps_guard = 1
            chosen = max(scored_sorted, key=lambda x: x["S_beam"])

    chosen_idx = int(chosen["idx"])
    for entry in scored:
        entry["chosen"] = int(entry["idx"] == chosen_idx)
    chosen_hyp = candidates[chosen_idx]
    entries_by_idx = {int(entry["idx"]): entry for entry in scored}

    runner_up_score = chosen["S_final"]
    if len(scored_sorted) > 1:
        for alt in scored_sorted:
            if int(alt["idx"]) != chosen_idx:
                runner_up_score = alt["S_final"]
                break
        else:
            runner_up_score = scored_sorted[1]["S_final"]
    raw_margin = float(chosen["S_final"] - runner_up_score)
    flip_attempted = int(chosen_idx != baseline_idx)
    if (
        conf_enabled
        and conf_mode == "calibrate"
        and flip_attempted
        and isinstance(conf_buffer, list)
        and math.isfinite(raw_margin)
    ):
        conf_buffer.append(raw_margin)

    conf_pass = True
    if conf_enabled and conf_mode == "apply" and flip_attempted:
        if conf_threshold is None:
            raise ValueError("Conformal threshold missing in apply mode; run calibration first.")
        if raw_margin < float(conf_threshold):
            conf_pass = False
            chosen_idx = baseline_idx
            chosen = entries_by_idx.get(baseline_idx, chosen)
            for entry in scored:
                entry["chosen"] = int(entry["idx"] == chosen_idx)
            chosen_hyp = candidates[chosen_idx]

    rerank_info = {
        "rerank_used": 1,
        "rerank_topk": len(candidates),
        "rerank_worst_step": int(chosen.get("worst_step", -1)),
        "rerank_H_before": float(chosen.get("H_before", 0.0)),
        "rerank_H_pano": float(chosen.get("H_pano", 0.0)),
        "rerank_dprogress": float(chosen.get("delta_progress", 0.0)),
        "rerank_p_top1": float(chosen.get("p_top1", 0.0)),
        "rerank_S_beam_top1": float(scored_sorted[0]["S_beam"]),
        "rerank_S_final_top1": float(scored_sorted[0]["S_final"]),
        "rerank_chosen_idx": chosen_idx,
        "rerank_eps_guard_hit": eps_guard,
        "rerank_beam_score_mean": mean,
        "rerank_beam_score_std": std,
        "rerank_scale_C": scale_C,
        "rerank_flip": int(chosen_idx != baseline_idx),
        "rerank_time_ms": elapsed_ms,
        "flip_attempted": flip_attempted,
        "cvar_margin": raw_margin,
        "score_margin": raw_margin,
        "spp_score": raw_margin,
        "conf_threshold": float(conf_threshold or 0.0),
        "conf_alpha": conf_alpha,
        "conf_mode": conf_mode,
        "conf_metric": conf_metric,
        "conf_pass": int(conf_pass),
    }
    return chosen_hyp, rerank_info, scored
def should_stop(
    state: Dict[str, Any],
    p_stop: float,
    H_hi: float,
    d_min: float,
    max_steps: int,
    *,
    patience: int = 1,
    majority_stop: bool = False,
    soft_dist: float = 3.0,
    need_heuristic_vote: bool = False,
    enter_thresh: Optional[float] = 3.0,
    hard_thresh: Optional[float] = 2.8,
    min_gain_on_cross: float = 0.2,
    disable_cross_stop: bool = True,
    disable_hard_stop: bool = True,
    assert_no_distance_when_disabled: bool = False,
    near_relax: bool = False,
    near_radius: float = 4.0,
) -> Tuple[bool, str, str]:
    """Heuristic STOP decision with logging.

    Args:
        state: dict containing ``probs`` (ndarray), ``stop_idx`` (int),
            ``step`` (int), ``dist`` (float), optionally ``entropy`` and
            ``progress_delta``.
        p_stop: stop probability threshold.
        H_hi: entropy threshold.
        d_min: minimum progress delta regarded as meaningful.
        max_steps: absolute step ceiling.
        patience: window length for progress/distance checks.
        majority_stop: enable majority voting across distance/entropy/progress.
        soft_dist: relaxed distance threshold counted as a vote.
        need_heuristic_vote: require at least one entropy/progress vote when triggered.
        enter_thresh: geodesic distance threshold to enter majority voting when enabled.
        hard_thresh: geodesic distance threshold for unconditional success when enabled.
        min_gain_on_cross: minimum geodesic improvement required to trigger ``distance:cross``.
        disable_cross_stop: when True, disable cross-distance vote entirely.
        disable_hard_stop: when True, disable hard-distance stop entirely.
        assert_no_distance_when_disabled: raise if disabled stops still trigger.
        near_relax: when True, loosen heuristic requirement near goal.
        near_radius: radius threshold for near-relax logic.
    """

    probs = np.asarray(state.get("probs", []), dtype=np.float64)
    if probs.size == 0:
        return False, "", ""

    step = int(state.get("step", 0))
    stop_idx = int(state.get("stop_idx", probs.size - 1))
    stop_prob_hat = float(state.get("stop_prob", probs[min(stop_idx, probs.size - 1)]))
    entropy = float(state.get("entropy", -np.sum(probs * np.log(probs + 1e-9))))
    progress_delta = float(state.get("progress_delta", 0.0))
    raw_distance_delta = float(state.get("dist_drop", state.get("distance_delta", 0.0)))
    if not math.isfinite(raw_distance_delta):
        raw_distance_delta = 0.0
    dist_success = float(state.get("dist_success", state.get("dist", float("inf"))))
    if not math.isfinite(dist_success):
        dist_success = float("inf")
    prev_dist_success = float(state.get("prev_dist_success", dist_success + raw_distance_delta))
    if not math.isfinite(prev_dist_success):
        prev_dist_success = dist_success + raw_distance_delta
    dist_drop = prev_dist_success - dist_success
    if not math.isfinite(dist_drop):
        dist_drop = raw_distance_delta
    if not math.isfinite(progress_delta) or abs(progress_delta) < 1e-6:
        progress_delta = -dist_drop  # shrinking distance -> positive proxy
    distance_delta = dist_drop

    min_gain = 0.0 if min_gain_on_cross is None else float(min_gain_on_cross)
    allow_hard = not disable_hard_stop and hard_thresh is not None
    allow_cross = not disable_cross_stop and enter_thresh is not None

    if allow_hard and hard_thresh is not None and dist_success <= hard_thresh:
        return True, "distance:hard", "distance"
    if (
        allow_cross
        and enter_thresh is not None
        and prev_dist_success > enter_thresh
        and dist_success <= enter_thresh
        and (
            (allow_hard and hard_thresh is not None and dist_success <= hard_thresh)
            or dist_drop >= min_gain
        )
    ):
        return True, "distance:cross", "distance"
    if allow_cross and enter_thresh is not None and dist_success <= enter_thresh:
        return False, "", "distance"

    reason: List[str] = []
    trigger = False

    distance_vote_enabled = allow_cross or allow_hard
    distance_vote = distance_vote_enabled and dist_success <= soft_dist
    cond_uncertain = stop_prob_hat >= p_stop and entropy >= H_hi
    distance_window = state.get("distance_window")
    if (
        majority_stop
        and patience >= 1
        and isinstance(distance_window, (list, tuple))
        and len(distance_window) >= patience
    ):
        recent_window = list(distance_window)[-patience:]
        cond_stalled = all(delta <= d_min for delta in recent_window)
    else:
        cond_stalled = float(state.get("distance_delta", progress_delta)) <= d_min

    satisfied = [distance_vote, cond_uncertain, cond_stalled]
    satisfied_count = sum(bool(x) for x in satisfied)
    heuristic_votes = sum(bool(x) for x in (cond_uncertain, cond_stalled))

    keep_stop = False
    near_zone = near_relax and dist_success <= near_radius
    if near_zone:
        keep_stop = heuristic_votes >= 1 and stop_prob_hat >= p_stop
        if need_heuristic_vote and heuristic_votes < 1:
            keep_stop = False
    else:
        if majority_stop:
            keep_stop = satisfied_count >= 2
            if need_heuristic_vote:
                keep_stop = keep_stop and heuristic_votes >= 1
        else:
            keep_stop = distance_vote and cond_uncertain
            if need_heuristic_vote and heuristic_votes < 1:
                keep_stop = False

    if distance_vote:
        reason.append("distance")
    if cond_uncertain:
        reason.append("entropy")
    if cond_stalled:
        reason.append("progress")
    if step >= max_steps:
        reason.append("max_steps")
        keep_stop = True

    if keep_stop:
        trigger = True

    combo_parts: List[str] = []
    if cond_uncertain:
        combo_parts.append("entropy")
    if cond_stalled:
        combo_parts.append("progress")
    if distance_vote:
        combo_parts.append("distance")
    combo = "+".join(combo_parts)

    if trigger:
        logger.info(
            "[STOP] step=%d dist=%.3f prob=%.3f entropy=%.3f dprog=%.3f reason=%s",
            step,
            dist_success,
            stop_prob_hat,
            entropy,
            progress_delta,
            "+".join(reason),
        )
        reason_str = "+".join(reason)
        if assert_no_distance_when_disabled:
            if (not allow_cross and reason_str == "distance:cross") or (not allow_hard and reason_str == "distance:hard"):
                raise AssertionError("Disabled distance stop triggered")
        return True, reason_str, combo

    return False, "", combo


def beam_decode(
    model: Any,
    env: Any,
    beam_k: int,
    alpha: float,
    max_steps: int,
    score_fn: Callable[[Dict[str, float]], float],
    *,
    use_smartstop: bool = False,
    p_stop: float = 0.5,
    H_hi: float = 1.5,
    d_min: float = 0.0,
    patience: int = 1,
    majority_stop: bool = False,
    entropy_smooth: bool = False,
    soft_dist: float = 3.0,
    need_heuristic_vote: bool = False,
    enter_thresh: Optional[float] = 3.0,
    hard_thresh: Optional[float] = 2.8,
    min_gain_on_cross: float = 0.2,
    disable_cross_stop: bool = True,
    disable_hard_stop: bool = True,
    assert_no_distance: bool = False,
    near_relax: bool = False,
    near_radius: float = 4.0,
    use_traj_rerank: bool = False,
    rerank_cfg: Optional[Dict[str, Any]] = None,
) -> Hypothesis:
    """Run beam-search decoding with length normalisation and heuristic stop control."""

    if beam_k < 1:
        raise ValueError("beam_k must be >= 1")

    state0 = env.reset()
    node0 = _get_node_id(state0)
    root_progress = float(getattr(state0, "progress", 0.0))
    root_distance = float(getattr(state0, "distance", float("inf")))
    root_shortest = float(getattr(state0, "start_distance", 0.0))

    root_score = score_fn(
        {
            "normalized_logprob": 0.0,
            "progress": root_progress,
            "detour_ratio": 0.0,
            "revisited": False,
            "finished": False,
        }
    )
    root = Hypothesis(
        node_path=[node0],
        action_path=[],
        sum_logprob=0.0,
        length=0,
        score=root_score,
        state=state0,
        path_len=0.0,
        path_entries=[{"node_id": node0, "step_length": 0.0}],
        aux={
            "progress": root_progress,
            "dist_success": root_distance,
            "prev_dist_success": root_distance,
            "shortest_est": root_shortest,
            "stop_idx": None,
            "stop_prob": 0.0,
            "progress_delta": 0.0,
            "distance_delta": 0.0,
            "stop_reason": "",
            "force_stop": False,
            "progress_window": [],
            "entropy_window": [],
            "distance_window": [],
            "heuristic_combo": "",
            "entropy_series": [],
            "entropy_smooth_series": [],
            "progress_delta_series": [],
            "distance_delta_series": [],
            "distance_series": [],
            "enter_resolved": enter_thresh,
            "hard_resolved": hard_thresh,
            "disable_cross": int(disable_cross_stop),
            "disable_hard": int(disable_hard_stop),
            "near_relax": int(near_relax),
            "near_radius": near_radius,
            # deliberation counters
            "delib_used": 0,
            "delib_limit": 0,
            "debug_total_steps": 0,
            "debug_top1_changed_steps": 0,
            "debug_exec_mismatch_steps": 0,
            "debug_stop_disabled": 0,
            "debug_force_swap_applied": 0,
        },
        finished=False,
        entropies=[],
        visited={node0},
        step_records=[],
    )

    counter = itertools.count()
    beam_heap: List[Tuple[float, int, Hypothesis]] = []
    heapq.heappush(beam_heap, (-root.score, next(counter), root))
    finished: List[Hypothesis] = []
    best_hypothesis = root
    steps = 0

    while beam_heap and steps < max_steps:
        steps += 1
        active: List[Hypothesis] = []
        for _ in range(min(beam_k, len(beam_heap))):
            active.append(heapq.heappop(beam_heap)[2])

        next_candidates: List[Hypothesis] = []

        for hyp in active:
            if hyp.finished:
                finished.append(hyp)
                continue

            logits, meta = model.predict(hyp.state, apply_dropout=False)
            probs = _softmax(logits)
            if probs.size == 0:
                continue

            base_candidate_ids = _candidate_ids_from_state(hyp.state)
            greedy_default = int(np.argmax(probs))
            entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
            entropy_window = list(hyp.aux.get("entropy_window", []))
            entropy_window.append(entropy)
            if len(entropy_window) > 2:
                entropy_window = entropy_window[-2:]
            if entropy_smooth and entropy_window:
                entropy_use = float(sum(entropy_window) / len(entropy_window))
            else:
                entropy_use = entropy

            stop_idx = int(meta.get("stop_idx", probs.size - 1))
            stop_idx = max(0, min(stop_idx, probs.size - 1))
            hyp.entropies.append(entropy)

            candidate_order = list(np.argsort(-probs)[:beam_k])
            if stop_idx not in candidate_order:
                candidate_order.append(stop_idx)
            seen_actions: Set[int] = set()
            filtered_order: List[int] = []
            for act in candidate_order:
                act = int(act)
                if act not in seen_actions:
                    filtered_order.append(act)
                    seen_actions.add(act)
            candidate_order = filtered_order
            greedy_choice = int(candidate_order[0]) if candidate_order else -1
            hyp.aux["delib_greedy_choice"] = greedy_choice

            # Deliberation (1-step lookahead) to refine the first picked action
            force_stop_now = False
            use_delib_flag = bool(globals().get("_ARGS_USE_DELIB", False))
            if use_delib_flag and not force_stop_now and probs.size > 1:
                # Initialize per-episode delib limit at first use
                delib_limit = int(globals().get("_ARGS_DELIB_LIMIT", 0))
                if hyp.aux.get("delib_limit", 0) == 0 and delib_limit > 0:
                    hyp.aux["delib_limit"] = delib_limit

                def _should_deliberate() -> bool:
                    # entropy gate
                    H_thr = float(globals().get("_ARGS_H_THR", 1.2))
                    M_thr = float(globals().get("_ARGS_M_THR", 0.05))
                    ent_ok = float(entropy_use) > H_thr
                    # margin gate (top1 - top2)
                    sorted_idx = np.argsort(-probs)
                    if len(sorted_idx) >= 2:
                        margin = float(probs[sorted_idx[0]] - probs[sorted_idx[1]])
                    else:
                        margin = 1.0
                    margin_ok = margin < M_thr
                    # progress stall (last 2 deltas <= 0)
                    stall_ok = False
                    if bool(globals().get("_ARGS_DELIB_USE_PROGRESS", True)):
                        w = list(hyp.aux.get("progress_window", []))
                        if len(w) >= 2:
                            stall_ok = all(v <= 0.0 for v in w[-2:])
                    # rate cap
                    horizon_need = int(globals().get("_ARGS_DELIB_HORIZON", 1))
                    horizon_need = max(1, min(2, horizon_need))
                    used = int(hyp.aux.get("delib_used", 0))
                    cap = int(hyp.aux.get("delib_limit", delib_limit))
                    cooldown_left = int(hyp.aux.get("delib_cooldown_left", 0))
                    if cooldown_left > 0:
                        hyp.aux["delib_cooldown_left"] = max(0, cooldown_left - 1)
                        return False
                    under_cap = cap <= 0 or (used + horizon_need) <= cap
                    gate_ok = (ent_ok and margin_ok) or stall_ok
                    return under_cap and gate_ok

                if _should_deliberate():
                    topk = int(globals().get("_ARGS_DELIB_TOPK", 2))
                    beta_d = float(globals().get("_ARGS_DELIB_BETA", 0.2))
                    mode = str(globals().get("_ARGS_DELIB_SCORE_MODE", "f1"))
                    w1 = float(globals().get("_ARGS_W1", 1.0))
                    w2 = float(globals().get("_ARGS_W2", 0.2))
                    w3 = float(globals().get("_ARGS_W3", 0.3))
                    eps = float(globals().get("_ARGS_DELIB_EPS", 0.0))
                    horizon_cfg = int(globals().get("_ARGS_DELIB_HORIZON", 1))
                    horizon_use = 1 if horizon_cfg <= 1 else 2
                    cur_prog = float(hyp.aux.get("progress", 0.0))
                    cur_dist = float(hyp.aux.get("dist_success", float("inf")))
                    k_idx: List[int] = []
                    best_action: Optional[int] = None
                    best_score = -float("inf")
                    best_info: Dict[str, Any] = {}
                    greedy_info: Dict[str, Any] = {}
                    greedy_score = -float("inf")
                    greedy_act = int(np.argmax(probs))
                    use_panorama = bool(globals().get("_ARGS_DELIB_PANORAMA", False))
                    pano_result: Optional[Dict[str, Any]] = None

                    if use_panorama:
                        pano_result = _deliberate_panorama(
                            env,
                            model,
                            hyp.state,
                            progress=cur_prog,
                            dist_success=cur_dist,
                            azim=int(globals().get("_ARGS_DELIB_PANO_AZIM", 4)),
                            fuse_mode=str(globals().get("_ARGS_DELIB_PANO_FUSE", "mean")),
                            w1=w1,
                            w2=w2,
                            w3=w3,
                            base_probs=probs,
                            base_logits=logits,
                            base_ids=base_candidate_ids,
                            stop_idx=stop_idx,
                            entropy_use=float(entropy_use),
                        )
                        if pano_result is None:
                            use_panorama = False
                        else:
                            best_action = int(pano_result.get("best_action", greedy_act))
                            best_score = float(pano_result.get("best_score", -float("inf")))
                            greedy_score = float(pano_result.get("greedy_score", -float("inf")))
                            best_info = {
                                "H1": float(entropy_use),
                                "H2": float(pano_result.get("entropy", entropy_use)),
                                "dprog1": 0.0,
                                "dprog2": float(pano_result.get("delta_progress", 0.0)),
                                "second_action": -1,
                            }
                            greedy_info = {
                                "H1": float(entropy_use),
                                "H2": float(entropy_use),
                                "dprog1": 0.0,
                                "dprog2": 0.0,
                                "second_action": -1,
                            }
                            hyp.aux["delib_panorama"] = 1
                            hyp.aux["delib_pano_k"] = int(pano_result.get("k", 0))
                            hyp.aux["delib_pano_entropy"] = float(pano_result.get("entropy", entropy_use))
                            hyp.aux["delib_pano_delta_progress"] = float(pano_result.get("delta_progress", 0.0))
                            hyp.aux["delib_pano_score"] = float(best_score)
                            hyp.aux["delib_pano_score_greedy"] = float(greedy_score)
                            hyp.aux["delib_pano_fuse"] = str(globals().get("_ARGS_DELIB_PANO_FUSE", "mean"))
                            hyp.aux["delib_pano_stop_prob"] = float(pano_result.get("stop_prob", 0.0))
                            hyp.aux["delib_topm"] = 0
                            hyp.aux["delib_early_stop"] = 0
                            k_idx = list(range(min(max(1, topk), probs.size)))
                            horizon_use = 1

                    if not use_panorama:
                        hyp.aux["delib_panorama"] = 0
                        if horizon_use == 1:
                            k_idx = list(np.argsort(-probs)[: max(1, min(topk, probs.size))])
                            if cur_dist > 3.0 and stop_idx in k_idx:
                                k_idx = [a for a in k_idx if a != int(stop_idx)] or [int(greedy_default)]
                            greedy_act = int(k_idx[0])
                            best_H = None
                            best_dp = None
                            for act in k_idx:
                                act = int(act)
                                sim_state = _clone_state(env, hyp.state)
                                sim_state, meta1 = _env_step(env, sim_state, act)
                                logits_next, _ = model.predict(sim_state, apply_dropout=False)
                                probs_next = _softmax(logits_next)
                                H_after = _entropy(probs_next)
                                prog_next = float(getattr(sim_state, "progress", meta1.get("progress", cur_prog)))
                                dprog = (prog_next - cur_prog)
                                if mode == "f1":
                                    score_val = (1.0 - H_after) + beta_d * dprog
                                elif mode == "f2":
                                    lp = math.log(max(probs[act], 1e-12))
                                    score_val = lp + beta_d * dprog
                                else:
                                    p_top1_next = float(np.max(probs_next)) if probs_next.size else 0.0
                                    score_val = w1 * (1.0 - H_after) + w2 * dprog + w3 * p_top1_next
                                if score_val > best_score:
                                    best_score = score_val
                                    best_action = act
                                    best_H = H_after
                                    best_dp = dprog

                            sim_state = _clone_state(env, hyp.state)
                            sim_state, meta1 = _env_step(env, sim_state, int(greedy_act))
                            logits_next, _ = model.predict(sim_state, apply_dropout=False)
                            probs_next = _softmax(logits_next)
                            greedy_H = _entropy(probs_next)
                            prog_next = float(getattr(sim_state, "progress", meta1.get("progress", cur_prog)))
                            dprog_g = (prog_next - cur_prog)
                            if mode == "f1":
                                greedy_score = (1.0 - greedy_H) + beta_d * dprog_g
                            elif mode == "f2":
                                lp_g = math.log(max(probs[int(greedy_act)], 1e-12))
                                greedy_score = lp_g + beta_d * dprog_g
                            else:
                                p_top1_next_g = float(np.max(probs_next)) if probs_next.size else 0.0
                                greedy_score = w1 * (1.0 - greedy_H) + w2 * dprog_g + w3 * p_top1_next_g

                            if best_dp is None:
                                best_dp = dprog_g
                            if best_H is None:
                                best_H = greedy_H
                            best_info = {
                                "H1": float(best_H),
                                "H2": float(best_H),
                                "dprog1": float(best_dp),
                                "dprog2": float(best_dp),
                                "second_action": -1,
                            }
                            greedy_info = {
                                "H1": float(greedy_H),
                                "H2": float(greedy_H),
                                "dprog1": float(dprog_g),
                                "dprog2": float(dprog_g),
                                "second_action": -1,
                            }
                            hyp.aux["delib_topm"] = 0
                            hyp.aux["delib_early_stop"] = 0
                        else:
                            topm = int(globals().get("_ARGS_DELIB_TOPM", 2))
                            gamma_d = float(globals().get("_ARGS_DELIB_GAMMA", 0.3))
                            alpha_norm = float(globals().get("_ARGS_ALPHA", 1.0))
                            result = _deliberate_two_step(
                                env,
                                model,
                                hyp,
                                probs,
                                stop_idx,
                                float(entropy_use),
                                int(greedy_default),
                                topk=topk,
                                topm=topm,
                                beta=beta_d,
                                gamma=gamma_d,
                                mode=mode,
                                w1=w1,
                                w2=w2,
                                w3=w3,
                                alpha_norm=alpha_norm,
                                horizon=horizon_use,
                                second_reduce=str(globals().get("_ARGS_DELIB_SECOND_REDUCE", "max")),
                            )
                            k_idx = [int(a) for a in result.get("k_idx", [])] or [int(greedy_default)]
                            best_action = result.get("best_action", k_idx[0])
                            best_score = float(result.get("best_score", -float("inf")))
                            greedy_act = int(result.get("greedy_action", k_idx[0]))
                            greedy_score = float(result.get("greedy_score", -float("inf")))
                            best_info = dict(result.get("best_info") or {})
                            greedy_info = dict(result.get("greedy_info") or {})
                            hyp.aux["delib_topm"] = int(result.get("topm", topm))
                            hyp.aux["delib_early_stop"] = int(result.get("early_stop_count", 0))

                    k_idx = k_idx or [int(greedy_default)]
                    best_info = dict(best_info or {})
                    greedy_info = dict(greedy_info or {})
                    best_score = float(best_score)
                    greedy_score = float(greedy_score)
                    if not math.isfinite(greedy_score):
                        greedy_score = 0.0
                    if not math.isfinite(best_score):
                        best_score = greedy_score

                    if best_action is not None and best_score >= greedy_score + eps:
                        if best_action in candidate_order:
                            candidate_order.remove(best_action)
                        candidate_order = [int(best_action)] + candidate_order
                        hyp.aux["delib_applied"] = 1
                        hyp.aux["delib_applies"] = int(hyp.aux.get("delib_applies", 0)) + 1
                        hyp.aux["delib_chosen"] = int(best_action)
                    else:
                        hyp.aux["delib_applied"] = 0
                        hyp.aux["delib_chosen"] = int(greedy_act)

                    dprog_best2 = float(best_info.get("dprog2", best_info.get("dprog1", 0.0)))
                    dprog_best1 = float(best_info.get("dprog1", dprog_best2))
                    H_best1 = float(best_info.get("H1", entropy_use))
                    H_best2 = float(best_info.get("H2", H_best1))
                    second_choice = int(best_info.get("second_action", -1))

                    hyp.aux["delib_triggered"] = 1
                    hyp.aux["delib_triggers"] = int(hyp.aux.get("delib_triggers", 0)) + 1
                    budget_cost = 1 if use_panorama else horizon_use
                    hyp.aux["delib_used"] = int(hyp.aux.get("delib_used", 0)) + budget_cost
                    hyp.aux["delib_score_best"] = float(best_score)
                    hyp.aux["delib_score_greedy"] = float(greedy_score)
                    hyp.aux["delib_H_before"] = float(entropy_use)
                    hyp.aux["delib_H_after"] = H_best2
                    hyp.aux["delib_delta_progress"] = dprog_best2
                    hyp.aux["delib_topk"] = int(len(k_idx))
                    hyp.aux["delib_h"] = 0 if use_panorama else int(horizon_use)
                    hyp.aux["delib_h1_delta_progress"] = dprog_best1
                    hyp.aux["delib_h2_delta_progress"] = dprog_best2
                    hyp.aux["delib_H_after1"] = H_best1
                    hyp.aux["delib_H_after2"] = H_best2
                    hyp.aux["delib_second_choice"] = second_choice
                    if "delib_topm" not in hyp.aux:
                        hyp.aux["delib_topm"] = 0
                    if "delib_early_stop" not in hyp.aux:
                        hyp.aux["delib_early_stop"] = 0
                    cooldown_steps = int(globals().get("_ARGS_DELIB_COOLDOWN", 0))
                    if cooldown_steps > 0:
                        hyp.aux["delib_cooldown_left"] = cooldown_steps
                else:
                    # don't reset totals, just mark last-step flags
                    hyp.aux["delib_triggered"] = 0
                    hyp.aux["delib_applied"] = 0
                    hyp.aux["delib_topk"] = 0
                    hyp.aux["delib_panorama"] = 0

            force_stop_now = False
            stop_reason = ""
            stop_combo = ""

            debug_disable_stop = bool(globals().get("_ARGS_DEBUG_DISABLE_STOP", False))
            hyp.aux["debug_stop_disabled"] = int(debug_disable_stop)
            if use_smartstop and not debug_disable_stop:
                stop_state = {
                    "probs": probs,
                    "stop_idx": stop_idx,
                    "stop_prob": float(probs[stop_idx]),
                    "entropy": entropy_use,
                    "progress_delta": hyp.aux.get("progress_delta", 0.0),
                    "dist_success": hyp.aux.get("dist_success", float("inf")),
                    "prev_dist_success": hyp.aux.get("prev_dist_success", float("inf")),
                    "dist_drop": hyp.aux.get("distance_delta", 0.0),
                    "distance_delta": hyp.aux.get("distance_delta", 0.0),
                    "step": hyp.length,
                    "progress_window": hyp.aux.get("progress_window", []),
                    "distance_window": hyp.aux.get("distance_window", []),
                    "soft_dist": soft_dist,
                }
                stop_trigger, reason, heuristic_combo = should_stop(
                    stop_state,
                    p_stop,
                    H_hi,
                    d_min,
                    max_steps,
                    patience=patience,
                    majority_stop=majority_stop,
                    soft_dist=soft_dist,
                    need_heuristic_vote=need_heuristic_vote,
                    enter_thresh=enter_thresh,
                    hard_thresh=hard_thresh,
                    min_gain_on_cross=min_gain_on_cross,
                    disable_cross_stop=disable_cross_stop,
                    disable_hard_stop=disable_hard_stop,
                    assert_no_distance_when_disabled=assert_no_distance,
                    near_relax=near_relax,
                    near_radius=near_radius,
                )
                if stop_trigger:
                    candidate_order = [stop_idx]
                    force_stop_now = True
                    stop_reason = reason
                    stop_combo = heuristic_combo or ""

            force_swap_flag = bool(globals().get("_ARGS_FORCE_SWAP_TOP1", False))
            swap_applied = 0
            if force_swap_flag and len(candidate_order) >= 2:
                candidate_order[0], candidate_order[1] = candidate_order[1], candidate_order[0]
                swap_applied = 1
            hyp.aux["debug_force_swap_applied"] = swap_applied

            applied_choice = int(candidate_order[0]) if candidate_order else -1
            top1_changed = int(
                applied_choice != greedy_choice and applied_choice >= 0 and greedy_choice >= 0
            )
            hyp.aux["delib_applied_choice"] = applied_choice
            hyp.aux["delib_top1_changed"] = top1_changed
            parent_pose_hash_before = _pose_hash(hyp.state)
            parent_rng_hash_before = _rng_hash()
            parent_total_steps = int(hyp.aux.get("debug_total_steps", 0))
            parent_top1_steps = int(hyp.aux.get("debug_top1_changed_steps", 0))
            parent_exec_mismatch = int(hyp.aux.get("debug_exec_mismatch_steps", 0))
            step_taken = 1 if candidate_order else 0
            step_total = parent_total_steps + step_taken
            step_top1_total = parent_top1_steps + top1_changed
            exec_mismatch_flag = 0
            slot0_bonus = float(globals().get("_ARGS_DELIB_SLOT0_BONUS", 0.0))
            generated_children: List[Hypothesis] = []

            for idx, action in enumerate(candidate_order):
                action = int(action)
                is_primary = idx == 0
                if is_primary and applied_choice >= 0:
                    assert action == applied_choice, "Applied choice mismatch before expansion"
                exec_choice = int(action) if is_primary else -1
                if is_primary:
                    exec_matches = 1 if exec_choice == applied_choice else 0
                else:
                    exec_matches = -1
                logprob = float(math.log(probs[action] + 1e-9))
                new_sum_logprob = hyp.sum_logprob + logprob
                new_length = hyp.length + 1

                branch_state = _clone_state(env, hyp.state)
                branch_state, meta_step = _env_step(env, branch_state, action)
                step_length = float(meta_step.get("step_length", 0.0))
                new_path_len = hyp.path_len + step_length

                progress = float(getattr(branch_state, "progress", meta_step.get("progress", 0.0)))
                prev_progress = float(hyp.aux.get("progress", 0.0))
                progress_delta = progress - prev_progress
                shortest_est = float(meta_step.get("shortest_est", hyp.aux.get("shortest_est", 0.0)))
                detour_ratio = 0.0 if shortest_est <= 1e-6 else new_path_len / max(shortest_est, 1e-6)

                node_next = _get_node_id(branch_state, meta_step)
                revisited = action != stop_idx and node_next in hyp.visited
                visited = set(hyp.visited)
                if action != stop_idx:
                    visited.add(node_next)

                normalized = new_sum_logprob / (max(1, new_length) ** alpha)
                dist_success = float(
                    meta_step.get(
                        "dist_success",
                        meta_step.get("dist", getattr(branch_state, "distance", float("inf"))),
                    )
                )
                prev_dist_success = float(hyp.aux.get("dist_success", float("inf")))
                if not math.isfinite(prev_dist_success):
                    prev_dist_success = dist_success
                if not math.isfinite(progress_delta):
                    progress_delta = 0.0
                distance_delta = prev_dist_success - dist_success if math.isfinite(dist_success) else 0.0

                window = list(hyp.aux.get("progress_window", []))
                window.append(progress_delta)
                if patience > 0:
                    window = window[-patience:]
                dist_window = list(hyp.aux.get("distance_window", []))
                dist_window.append(distance_delta)
                if patience > 0:
                    dist_window = dist_window[-patience:]

                finished_flag = bool(
                    (action == stop_idx and (dist_success <= 3.0 or force_stop_now))
                    or getattr(branch_state, "done", False)
                )
                stop_reason_action = ""
                heuristic_combo_action = ""
                if force_stop_now and action == stop_idx:
                    if stop_reason.startswith("distance:"):
                        stop_reason_action = stop_reason
                        heuristic_combo_action = stop_combo or "distance"
                    elif stop_reason:
                        stop_reason_action = f"heuristic:{stop_reason}"
                        heuristic_combo_action = stop_combo or ""
                    else:
                        stop_reason_action = "heuristic"
                        heuristic_combo_action = stop_combo or ""
                elif finished_flag and action == stop_idx and dist_success <= 3.0:
                    stop_reason_action = "distance"
                    heuristic_combo_action = stop_combo or "distance"

                entropy_series = list(hyp.aux.get("entropy_series", []))
                entropy_series.append(float(entropy))
                entropy_smooth_series = list(hyp.aux.get("entropy_smooth_series", []))
                entropy_smooth_series.append(float(entropy_use))
                progress_delta_series = list(hyp.aux.get("progress_delta_series", []))
                progress_delta_series.append(float(progress_delta))
                distance_delta_series = list(hyp.aux.get("distance_delta_series", []))
                distance_delta_series.append(float(distance_delta))
                distance_series = list(hyp.aux.get("distance_series", []))
                distance_series.append(float(dist_success))

                features = {
                    "normalized_logprob": normalized,
                    "progress": progress,
                    "detour_ratio": detour_ratio,
                    "revisited": revisited,
                    "finished": finished_flag,
                }
                score = score_fn(features)
                if finished_flag and action == stop_idx:
                    score += 0.3
                if is_primary and slot0_bonus != 0.0:
                    score += slot0_bonus

                node_path = list(hyp.node_path)
                if action != stop_idx:
                    node_path.append(node_next)
                action_path = list(hyp.action_path)
                action_path.append(action)

                if hasattr(branch_state, "path_entries"):
                    branch_entries = list(branch_state.path_entries)
                else:
                    branch_entries = list(hyp.path_entries)
                    if action != stop_idx:
                        branch_entries.append({"node_id": node_next, "step_length": step_length})

                aux = {
                    "progress": progress,
                    "dist_success": dist_success,
                    "prev_dist_success": prev_dist_success,
                    "shortest_est": shortest_est,
                    "stop_idx": stop_idx,
                    "stop_prob": float(probs[stop_idx]),
                    "progress_delta": progress_delta,
                    "distance_delta": distance_delta,
                    "stop_reason": stop_reason_action,
                    "force_stop": force_stop_now and action == stop_idx,
                    "progress_window": window,
                    "entropy_window": entropy_window,
                    "distance_window": dist_window,
                    "heuristic_combo": heuristic_combo_action,
                    "entropy_series": entropy_series,
                    "entropy_smooth_series": entropy_smooth_series,
                    "progress_delta_series": progress_delta_series,
                    "distance_delta_series": distance_delta_series,
                    "distance_series": distance_series,
                    "enter_resolved": hyp.aux.get("enter_resolved"),
                    "hard_resolved": hyp.aux.get("hard_resolved"),
                    "disable_cross": hyp.aux.get("disable_cross"),
                    "disable_hard": hyp.aux.get("disable_hard"),
                    "near_relax": hyp.aux.get("near_relax"),
                    "near_radius": hyp.aux.get("near_radius"),
                    "delib_exec_choice": exec_choice,
                    "delib_exec_matches_top1": exec_matches,
                    "pose_hash_before": parent_pose_hash_before,
                    "pose_hash_after": parent_pose_hash_before,
                    "rng_hash_before": parent_rng_hash_before,
                    "rng_hash_after": parent_rng_hash_before,
                    "delib_applied_choice": applied_choice,
                    "delib_top1_changed": top1_changed,
                    "delib_greedy_choice": hyp.aux.get("delib_greedy_choice", -1),
                    "debug_force_swap_applied": hyp.aux.get("debug_force_swap_applied", 0),
                }
                step_records = list(hyp.step_records)
                step_records.append(
                    {
                        "state": _clone_state(env, hyp.state),
                        "entropy": float(entropy_use),
                        "progress": float(hyp.aux.get("progress", 0.0)),
                        "dist_success": float(hyp.aux.get("dist_success", float("inf"))),
                        "stop_prob": float(probs[stop_idx]),
                        "action": int(action),
                        "step_index": int(hyp.length),
                        "num_actions": int(probs.size),
                        "p_top1_base": float(np.max(probs)) if probs.size else 0.0,
                        "candidate_ids": list(base_candidate_ids),
                    }
                )
                # carry deliberation diagnostics forward
                for k in (
                    "delib_triggered",
                    "delib_applied",
                    "delib_chosen",
                    "delib_score_best",
                    "delib_score_greedy",
                    "delib_H_before",
                    "delib_H_after",
                    "delib_delta_progress",
                    "delib_panorama",
                    "delib_pano_k",
                    "delib_pano_entropy",
                    "delib_pano_delta_progress",
                    "delib_pano_score",
                    "delib_pano_score_greedy",
                    "delib_pano_fuse",
                    "delib_pano_stop_prob",
                    "delib_h",
                    "delib_topm",
                    "delib_h1_delta_progress",
                    "delib_h2_delta_progress",
                    "delib_H_after1",
                    "delib_H_after2",
                    "delib_second_choice",
                    "delib_early_stop",
                    "delib_cooldown_left",
                    "delib_used",
                    "delib_limit",
                    "delib_topk",
                    "delib_triggers",
                    "delib_applies",
                    "delib_greedy_choice",
                    "delib_applied_choice",
                    "delib_top1_changed",
                    "delib_exec_choice",
                    "delib_exec_matches_top1",
                    "pose_hash_before",
                    "pose_hash_after",
                    "rng_hash_before",
                    "rng_hash_after",
                    "debug_total_steps",
                    "debug_top1_changed_steps",
                    "debug_exec_mismatch_steps",
                    "debug_force_swap_applied",
                    "debug_stop_disabled",
                ):
                    if k in hyp.aux:
                        aux[k] = hyp.aux[k]

                new_hyp = Hypothesis(
                    node_path=node_path,
                    action_path=action_path,
                    sum_logprob=new_sum_logprob,
                    length=new_length,
                    score=score,
                    state=branch_state,
                    path_len=new_path_len,
                    path_entries=branch_entries,
                    aux=aux,
                    finished=finished_flag,
                    entropies=list(hyp.entropies),
                    visited=visited,
                    step_records=step_records,
                )

                if score > best_hypothesis.score:
                    best_hypothesis = new_hyp

                if finished_flag:
                    finished.append(new_hyp)
                else:
                    next_candidates.append(new_hyp)
                generated_children.append(new_hyp)

            parent_pose_hash_after = _pose_hash(hyp.state)
            parent_rng_hash_after = _rng_hash()
            pose_mismatch_flag = int(parent_pose_hash_after != parent_pose_hash_before)
            rng_mismatch_flag = int(parent_rng_hash_after != parent_rng_hash_before)
            if pose_mismatch_flag:
                logger.warning("Pose hash mismatch detected on hypothesis expansion")
            if rng_mismatch_flag:
                logger.warning("RNG hash mismatch detected on hypothesis expansion")

            aggregated_exec_total = parent_exec_mismatch + exec_mismatch_flag
            for child in generated_children:
                child.aux["pose_hash_after"] = parent_pose_hash_after
                child.aux["rng_hash_after"] = parent_rng_hash_after
                child.aux["debug_total_steps"] = step_total
                child.aux["debug_top1_changed_steps"] = step_top1_total
                child.aux["debug_exec_mismatch_steps"] = aggregated_exec_total
                child.aux["debug_pose_mismatch"] = pose_mismatch_flag
                child.aux["debug_rng_mismatch"] = rng_mismatch_flag

            for cand in next_candidates:
                heapq.heappush(beam_heap, (-cand.score, next(counter), cand))

    primary_best = max(finished, key=lambda hyp: hyp.score) if finished else best_hypothesis

    if use_traj_rerank and rerank_cfg:
        candidate_source = finished if finished else [primary_best]
        top_candidates = _collect_top_candidates(candidate_source, list(beam_heap), rerank_cfg.get("topk", 1))
        if not top_candidates:
            top_candidates = [primary_best]
        if top_candidates:
            chosen_hyp, rerank_info, rerank_dump = rerank_with_pano(model, env, top_candidates, rerank_cfg)
            if rerank_info:
                chosen_hyp.aux.update(rerank_info)
            if rerank_dump:
                chosen_hyp.aux["rerank_dump"] = rerank_dump
            return chosen_hyp
        else:
            primary_best.aux.setdefault("rerank_used", 0)
            primary_best.aux.setdefault("rerank_beam_score_mean", float(primary_best.score))
            primary_best.aux.setdefault("rerank_beam_score_std", 0.0)
            primary_best.aux.setdefault("rerank_scale_C", 1.0)
            return primary_best

    if finished:
        return primary_best
    return best_hypothesis

def build_score_fn(
    beta: float,
    lambda_: float,
    loop_penalty: float,
    *,
    enable_progress: bool = True,
    enable_detour: bool = True,
    enable_loop_penalty: bool = True,
) -> Callable[[Dict[str, float]], float]:
    """Create a scoring function that mixes log-prob, progress and detour terms."""

    def _score(features: Dict[str, float]) -> float:
        score = float(features.get("normalized_logprob", 0.0))
        if enable_progress and beta != 0.0:
            score += beta * float(features.get("progress", 0.0))
        if enable_detour and lambda_ != 0.0:
            score -= lambda_ * float(features.get("detour_ratio", 0.0))
        if enable_loop_penalty and loop_penalty != 0.0 and features.get("revisited", False):
            score -= loop_penalty
        return score

    return _score


def greedy_decode(
    model: Any,
    env: Any,
    alpha: float,
    max_steps: int,
    score_fn: Callable[[Dict[str, float]], float],
    *,
    use_smartstop: bool = False,
    p_stop: float = 0.5,
    H_hi: float = 1.5,
    d_min: float = 0.0,
    patience: int = 1,
    majority_stop: bool = False,
    entropy_smooth: bool = False,
    soft_dist: float = 3.0,
    need_heuristic_vote: bool = False,
    enter_thresh: Optional[float] = 3.0,
    hard_thresh: Optional[float] = 2.8,
    min_gain_on_cross: float = 0.2,
    disable_cross_stop: bool = True,
    disable_hard_stop: bool = True,
    assert_no_distance: bool = False,
    near_relax: bool = False,
    near_radius: float = 4.0,
) -> Hypothesis:
    return beam_decode(
        model,
        env,
        beam_k=1,
        alpha=alpha,
        max_steps=max_steps,
        score_fn=score_fn,
        use_smartstop=use_smartstop,
        p_stop=p_stop,
        H_hi=H_hi,
        d_min=d_min,
        patience=patience,
        majority_stop=majority_stop,
        entropy_smooth=entropy_smooth,
        soft_dist=soft_dist,
        need_heuristic_vote=need_heuristic_vote,
        enter_thresh=enter_thresh,
        hard_thresh=hard_thresh,
        min_gain_on_cross=min_gain_on_cross,
        disable_cross_stop=disable_cross_stop,
        disable_hard_stop=disable_hard_stop,
        assert_no_distance=assert_no_distance,
        near_relax=near_relax,
        near_radius=near_radius,
    )


def _load_adapter():
    try:
        from . import inference_adapter as adapter  # type: ignore
    except ImportError:
        import inference_adapter as adapter  # type: ignore
    return adapter


def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expect boolean or 1/0, got {v}")


def add_bool(parser, name, default=False, help=""):
    return parser.add_argument(
        name,
        nargs="?",
        const=True,
        default=default,
        type=str2bool,
        help=help,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="VLN inference runner")
    parser.add_argument("--mode", choices=["greedy", "beam", "combo"], default="beam")
    parser.add_argument("--beam_k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.05)
    parser.add_argument("--loop_penalty", type=float, default=1.0)
    add_bool(parser, "--use_dedupe", default=False)
    parser.add_argument("--min_step_m", type=float, default=0.2)
    add_bool(parser, "--use_zigzag", default=False)
    add_bool(parser, "--use_smartstop", default=False)
    parser.add_argument("--p_stop", type=float, default=0.5)
    parser.add_argument("--H_hi", type=float, default=1.5)
    parser.add_argument("--d_min", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=1)
    add_bool(parser, "--majority_stop", default=False)
    add_bool(parser, "--need_heuristic_vote", default=False)
    add_bool(parser, "--entropy_smooth", default=False)
    parser.add_argument("--soft_dist", type=float, default=3.0)
    # deliberation (micro-exploration) controls
    add_bool(parser, "--use_delib", default=False)
    parser.add_argument("--H_thr", type=float, default=1.2)
    parser.add_argument("--M_thr", type=float, default=0.05)
    add_bool(parser, "--delib_use_progress", default=True)
    parser.add_argument("--delib_topk", type=int, default=2)
    parser.add_argument("--delib_beta", type=float, default=0.2)
    parser.add_argument("--delib_rate_cap", type=float, default=0.25)
    parser.add_argument("--delib_horizon", type=int, default=1, help="Rollout depth for deliberation (1=baseline, 2=two-step)")
    parser.add_argument("--delib_topm", type=int, default=2, help="Second-step top-m width when --delib_horizon > 1")
    parser.add_argument("--delib_gamma", type=float, default=0.3, help="Certainty weight (1-H) for F2 two-step scoring")
    add_bool(parser, "--delib_panorama", default=False)
    parser.add_argument("--delib_panorama_azim", type=int, default=4, help="Number of azimuth samples for panorama deliberation")
    parser.add_argument("--delib_pano_fuse", choices=["mean", "logits"], default="mean", help="Fusion method for panorama logits")
    parser.add_argument("--delib_cooldown", type=int, default=0, help="Steps to wait before next deliberation trigger")
    parser.add_argument("--delib_stop_bonus", type=float, default=0.0, help="Bonus weight * p_stop when near goal")
    add_bool(parser, "--force_swap_top1", default=False, help="Debug: force swap top-2 actions before expansion")
    add_bool(parser, "--debug_disable_stop", default=False, help="Debug: disable smart stop logic entirely")
    parser.add_argument(
        "--delib_score_mode",
        choices=["f1", "f2", "f3"],
        default="f1",
        help="Scoring mode for 1-step deliberation: f1=(1-H)+beta*dprog; f2=logprob+beta*dprog; f3=w1*(1-H)+w2*dprog+w3*p_top1_next",
    )
    parser.add_argument(
        "--delib_second_reduce",
        choices=["max", "expect"],
        default="max",
        help="Reduction for second-step branches when --delib_horizon>1: max (default) or expectation",
    )
    add_bool(parser, "--use_traj_rerank", default=False, help="Enable trajectory-level rerank after beam search")
    parser.add_argument("--rerank_topk", type=int, default=5, help="Top-K beam candidates to rerank")
    parser.add_argument("--rerank_pano_azim", type=int, default=8, help="Azimuth samples for rerank panorama probe")
    parser.add_argument("--rerank_pano_fuse", choices=["logits", "mean"], default="logits")
    parser.add_argument(
        "--rerank_worst",
        choices=["entropy", "entropy_stopmix"],
        default="entropy",
        help="Criterion for selecting the step to probe",
    )
    parser.add_argument("--rerank_mu", type=float, default=0.0, help="Stop mix coefficient when rerank_worst=entropy_stopmix")
    parser.add_argument("--rerank_w1", type=float, default=1.0, help="Weight for entropy term during rerank")
    parser.add_argument("--rerank_w2", type=float, default=0.2, help="Weight for progress gain during rerank")
    parser.add_argument("--rerank_w3", type=float, default=0.5, help="Weight for confidence term during rerank")
    parser.add_argument("--rerank_rlen", type=float, default=0.0, help="Length regularizer weight for rerank")
    parser.add_argument("--rerank_zeta", type=float, default=0.0, help="Stop probability reward weight for rerank")
    add_bool(parser, "--rerank_scale_from_beam", default=False, help="Scale rerank reward by |mean(S_beam)|")
    parser.add_argument("--rerank_eps", type=float, default=0.0, help="Minimum gap required to accept rerank override")
    parser.add_argument("--rerank_dump", type=str, default="", help="Optional JSONL file for rerank candidate dumps")
    add_bool(parser, "--rerank_use_Hnorm", default=False, help="Normalize entropy term by log|A| when computing reward")
    add_bool(parser, "--rerank_req_hd", default=False, help="Require minimum entropy drop before rerank applies")
    add_bool(parser, "--rerank_req_dp", default=False, help="Require minimum top1-prob lift before rerank applies")
    parser.add_argument("--rerank_tau_h", type=float, default=0.15, help="Threshold for normalized entropy drop")
    parser.add_argument("--rerank_tau_p", type=float, default=0.1, help="Threshold for top1 probability increase")
    parser.add_argument("--rerank_min_pano_top1", type=float, default=0.0, help="Minimum pano top-1 probability required when --rerank_req_dp is set")
    # AGE uses an optional shadow planner to choose the trajectory step where
    # the existing panorama reranker should spend its probe budget.
    add_bool(parser, "--use_llm_planner", default=False, help="Use a shadow LLM planner for AGE entropy")
    parser.add_argument("--llm_entropy_src", choices=["action", "plan"], default="action")
    parser.add_argument("--llm_model", type=str, default="", help="Optional Hugging Face model for the shadow planner")
    parser.add_argument("--llm_device", type=str, default="cpu")
    parser.add_argument("--llm_topk", type=int, default=5)
    parser.add_argument("--llm_temp", type=float, default=1.0)
    add_bool(parser, "--age_trigger", default=False, help="Use AGE to select the rerank probe step")
    parser.add_argument("--age_norm", choices=["minmax", "none"], default="minmax")
    parser.add_argument("--age_w_int", type=float, default=1.0, help="AGE internal-uncertainty weight")
    parser.add_argument("--age_w_ext", type=float, default=1.0, help="AGE action-confidence weight")
    parser.add_argument("--age_eps", type=float, default=0.0, help="Minimum AGE risk before probing")
    parser.add_argument("--age_gate_tau_h", type=float, default=0.0, help="Minimum entropy span for an AGE probe")
    parser.add_argument("--age_gate_tau_p", type=float, default=0.0, help="Minimum top-1 probability span for an AGE probe")
    parser.add_argument("--age_clip_backend", choices=["deterministic", "dummy", "openclip", "clip"], default="deterministic")
    parser.add_argument("--age_clip_model", type=str, default="ViT-B-16")
    parser.add_argument("--age_clip_pretrained", type=str, default="openai")
    parser.add_argument("--age_clip_pool", choices=["max", "mean", "topk-mean"], default="max")
    parser.add_argument("--age_clip_topk", type=int, default=1)
    parser.add_argument("--age_clip_views", type=int, default=1, help="Reserved maximum number of supplied RGB panorama views")
    parser.add_argument("--age_device", type=str, default="cpu")
    add_bool(parser, "--age_force_offline", default=False, help="Force deterministic AGE backends for smoke tests")
    add_bool(parser, "--use_conformal", default=False, help="Enable conformal guard on rerank flips")
    parser.add_argument("--conf_mode", choices=["calibrate", "apply"], default="calibrate", help="Conformal mode (calibrate/apply)")
    parser.add_argument("--conf_metric", choices=["cvar_margin"], default="cvar_margin", help="Metric stored for conformal guard")
    parser.add_argument("--conf_alpha", type=float, default=0.10, help="Target alpha when calibrating conformal guard")
    parser.add_argument("--conf_path", type=str, default="", help="Path to write/read conformal guard JSON")
    parser.add_argument("--w1", type=float, default=1.0)
    parser.add_argument("--w2", type=float, default=0.2)
    parser.add_argument("--w3", type=float, default=0.3)
    parser.add_argument("--delib_eps", type=float, default=0.0, help="Apply only if best >= greedy + eps")
    parser.add_argument(
        "--enter_thresh",
        type=none_or_float,
        default=None,
        help="Use 'None' to disable enter threshold",
    )
    parser.add_argument(
        "--hard_thresh",
        type=none_or_float,
        default=None,
        help="Use 'None' to disable hard stop",
    )
    parser.add_argument(
        "--min_gain_on_cross",
        type=none_or_float,
        default=None,
        help="Use 'None' to disable minimum gain requirement",
    )
    add_bool(parser, "--disable_cross_stop", default=True)
    add_bool(parser, "--disable_hard_stop", default=True)
    parser.add_argument("--assert_no_distance_when_disabled", type=int, default=0)
    add_bool(parser, "--near_relax", default=False)
    parser.add_argument("--near_radius", type=float, default=4.0)
    parser.add_argument("--split", type=str, default="val_seen")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--num_episodes", type=int, default=None)
    parser.add_argument("--log", type=str, default="")
    parser.add_argument("--output_csv", type=str, default="logs/inference_log.csv")
    parser.add_argument("--run_tests", action="store_true")
    parser.add_argument(
        "--unit_test",
        nargs="?",
        const="all",
        choices=["all", "beam", "dedupe"],
        help="Run built-in unit tests (beam, dedupe, or all).",
    )
    args = parser.parse_args(argv)

    if args.run_tests or args.unit_test:
        test_mode = args.unit_test if args.unit_test else "all"
        _run_unit_tests(test_mode)
        return

    logging.basicConfig(level=logging.INFO)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    enter_thresh_resolved = _float_or_none(args.enter_thresh)
    hard_thresh_resolved = _float_or_none(args.hard_thresh)
    min_gain_resolved = _float_or_none(args.min_gain_on_cross)
    disable_cross_stop = bool(args.disable_cross_stop)
    disable_hard_stop = bool(args.disable_hard_stop)
    assert_no_distance = bool(args.assert_no_distance_when_disabled)
    near_relax_flag = bool(args.near_relax)
    near_radius = float(args.near_radius)

    enter_display = "None" if enter_thresh_resolved is None else f"{enter_thresh_resolved:.3f}"
    hard_display = "None" if hard_thresh_resolved is None else f"{hard_thresh_resolved:.3f}"
    min_gain_display = "None" if min_gain_resolved is None else f"{min_gain_resolved:.3f}"
    print(
        "RESOLVED_STOP_FLAGS: enter={enter} hard={hard} min_gain={mg} disable_cross={dc} disable_hard={dh} near_relax={nr} near_radius={rad:.2f}".format(
            enter=enter_display,
            hard=hard_display,
            mg=min_gain_display,
            dc=int(disable_cross_stop),
            dh=int(disable_hard_stop),
            nr=int(near_relax_flag),
            rad=near_radius,
        )
    )

    adapter = _load_adapter()
    model, env = adapter.build_model_and_env(args)

    if (
        args.age_trigger
        and args.age_clip_backend in {"openclip", "clip"}
        and not callable(getattr(env, "get_pano_rgb_views", None))
    ):
        logger.warning(
            "[age] this environment exposes navigation features but no RGB panorama provider; "
            "CLIP scores will be marked with clip_input_available=0 and must not be treated as visual grounding."
        )

    score_fn = build_score_fn(
        beta=args.beta,
        lambda_=args.lambda_,
        loop_penalty=args.loop_penalty,
    )

    # expose deliberation config to beam function via globals (lightweight wiring)
    globals()["_ARGS_USE_DELIB"] = bool(args.use_delib)
    globals()["_ARGS_H_THR"] = float(args.H_thr)
    globals()["_ARGS_M_THR"] = float(args.M_thr)
    globals()["_ARGS_DELIB_USE_PROGRESS"] = bool(args.delib_use_progress)
    globals()["_ARGS_DELIB_TOPK"] = int(args.delib_topk)
    globals()["_ARGS_DELIB_BETA"] = float(args.delib_beta)
    globals()["_ARGS_DELIB_HORIZON"] = int(max(1, args.delib_horizon))
    globals()["_ARGS_DELIB_TOPM"] = int(max(1, args.delib_topm))
    globals()["_ARGS_DELIB_GAMMA"] = float(args.delib_gamma)
    globals()["_ARGS_DELIB_PANORAMA"] = bool(args.delib_panorama)
    globals()["_ARGS_DELIB_PANO_AZIM"] = int(max(1, args.delib_panorama_azim))
    globals()["_ARGS_DELIB_PANO_FUSE"] = str(args.delib_pano_fuse)
    globals()["_ARGS_DELIB_COOLDOWN"] = int(max(0, args.delib_cooldown))
    globals()["_ARGS_DELIB_STOP_BONUS"] = float(args.delib_stop_bonus)
    globals()["_ARGS_FORCE_SWAP_TOP1"] = bool(args.force_swap_top1)
    globals()["_ARGS_DEBUG_DISABLE_STOP"] = bool(args.debug_disable_stop)
    # Rate cap as absolute step budget
    globals()["_ARGS_DELIB_LIMIT"] = int(max(0, round(args.delib_rate_cap * args.max_steps)))
    globals()["_ARGS_DELIB_SCORE_MODE"] = str(args.delib_score_mode)
    globals()["_ARGS_DELIB_SECOND_REDUCE"] = str(args.delib_second_reduce)
    globals()["_ARGS_W1"] = float(args.w1)
    globals()["_ARGS_W2"] = float(args.w2)
    globals()["_ARGS_W3"] = float(args.w3)
    globals()["_ARGS_DELIB_EPS"] = float(args.delib_eps)
    globals()["_ARGS_ALPHA"] = float(args.alpha)

    conformal_cfg = {
        "enabled": bool(args.use_conformal),
        "mode": str(args.conf_mode),
        "metric": str(args.conf_metric),
        "alpha": float(args.conf_alpha),
        "path": args.conf_path.strip(),
        "threshold": None,
        "buffer": [],
    }
    if conformal_cfg["enabled"]:
        if not conformal_cfg["path"]:
            raise ValueError("When --use_conformal is enabled, --conf_path must be provided")
        if not bool(args.use_traj_rerank):
            logger.warning("--use_conformal ignored because --use_traj_rerank is disabled.")
            conformal_cfg["enabled"] = False
        elif conformal_cfg["mode"] == "apply":
            if not os.path.exists(conformal_cfg["path"]):
                raise ValueError(f"Conformal config not found: {conformal_cfg['path']}")
            with open(conformal_cfg["path"], "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            threshold_val = payload.get("threshold")
            if threshold_val is None:
                raise ValueError(f"Conformal config missing threshold: {conformal_cfg['path']}")
            conformal_cfg["threshold"] = float(threshold_val)
            if "alpha" in payload:
                conformal_cfg["alpha"] = float(payload["alpha"])
            if payload.get("metric") and payload["metric"] != conformal_cfg["metric"]:
                logger.warning(
                    "Conformal metric mismatch (expected %s, file %s)",
                    conformal_cfg["metric"],
                    payload.get("metric"),
                )

    llm_cfg: Dict[str, Any] = {
        "adapter": None,
        "topk": max(1, int(args.llm_topk)),
        "temperature": float(args.llm_temp),
    }
    if args.use_llm_planner and args.llm_entropy_src == "plan":
        from adapters.llm_planner_adapter import build_adapter

        llm_cfg["adapter"] = build_adapter(
            {
                "model": args.llm_model or None,
                "device": args.llm_device,
            }
        )

    age_cfg: Dict[str, Any] = {
        "enabled": bool(args.age_trigger),
        "entropy_src": str(args.llm_entropy_src),
        "norm": str(args.age_norm),
        "w_int": float(args.age_w_int),
        "w_ext": float(args.age_w_ext),
        "eps": float(args.age_eps),
        "tau_h": float(args.age_gate_tau_h),
        "tau_p": float(args.age_gate_tau_p),
        "clip_backend": None,
        "clip_pool": str(args.age_clip_pool),
        "clip_topk": max(1, int(args.age_clip_topk)),
        "clip_views": max(1, int(args.age_clip_views)),
    }
    if age_cfg["enabled"]:
        from tools.clip_backend import build_backend

        age_cfg["clip_backend"] = build_backend(
            args.age_clip_backend,
            force_offline=bool(args.age_force_offline),
            model_name=args.age_clip_model,
            pretrained=args.age_clip_pretrained,
            device=args.age_device,
        )

    rerank_enabled = bool(args.use_traj_rerank)
    rerank_dump_path = args.rerank_dump.strip()
    if rerank_enabled and not rerank_dump_path:
        rerank_dump_path = os.path.join("results", "rerank_dump.jsonl")
    rerank_cfg = {
        "enabled": rerank_enabled,
        "topk": max(1, int(args.rerank_topk)),
        "pano_azim": max(1, int(args.rerank_pano_azim)),
        "pano_fuse": str(args.rerank_pano_fuse),
        "worst_mode": str(args.rerank_worst),
        "worst_mu": float(args.rerank_mu),
        "w1": float(args.rerank_w1),
        "w2": float(args.rerank_w2),
        "w3": float(args.rerank_w3),
        "rlen": float(args.rerank_rlen),
        "zeta": float(args.rerank_zeta),
        "scale_from_beam": bool(args.rerank_scale_from_beam),
        "eps": float(args.rerank_eps),
        "dump_path": rerank_dump_path,
        "use_Hnorm": bool(args.rerank_use_Hnorm),
        "require_hd": bool(args.rerank_req_hd),
        "require_dp": bool(args.rerank_req_dp),
        "tau_h": float(args.rerank_tau_h),
        "tau_p": float(args.rerank_tau_p),
        "min_pano_top1": float(args.rerank_min_pano_top1),
        "conformal": conformal_cfg,
        "llm": llm_cfg,
        "age": age_cfg,
    }
    if rerank_dump_path:
        os.makedirs(os.path.dirname(rerank_dump_path) or ".", exist_ok=True)
        with open(rerank_dump_path, "w", encoding="utf-8") as dump_file:
            dump_file.write("")

    rows: List[Dict[str, Any]] = []
    rows_json: List[Dict[str, Any]] = []
    episode_idx = 0
    while args.num_episodes is None or episode_idx < args.num_episodes:
        try:
            if args.mode == "greedy":
                hypothesis = greedy_decode(
                    model,
                    env,
                    alpha=args.alpha,
                    max_steps=args.max_steps,
                    score_fn=score_fn,
                    use_smartstop=args.use_smartstop,
                    p_stop=args.p_stop,
                    H_hi=args.H_hi,
                    d_min=args.d_min,
                    patience=args.patience,
                    majority_stop=args.majority_stop,
                    entropy_smooth=args.entropy_smooth,
                    soft_dist=args.soft_dist,
                    need_heuristic_vote=bool(args.need_heuristic_vote),
                    enter_thresh=enter_thresh_resolved,
                    hard_thresh=hard_thresh_resolved,
                    min_gain_on_cross=min_gain_resolved,
                    disable_cross_stop=disable_cross_stop,
                    disable_hard_stop=disable_hard_stop,
                    assert_no_distance=assert_no_distance,
                    near_relax=near_relax_flag,
                    near_radius=near_radius,
                )
            else:
                hypothesis = beam_decode(
                    model,
                    env,
                    beam_k=args.beam_k,
                    alpha=args.alpha,
                    max_steps=args.max_steps,
                    score_fn=score_fn,
                    use_smartstop=args.use_smartstop,
                    p_stop=args.p_stop,
                    H_hi=args.H_hi,
                    d_min=args.d_min,
                    patience=args.patience,
                    majority_stop=args.majority_stop,
                    entropy_smooth=args.entropy_smooth,
                    soft_dist=args.soft_dist,
                    need_heuristic_vote=bool(args.need_heuristic_vote),
                    enter_thresh=enter_thresh_resolved,
                    hard_thresh=hard_thresh_resolved,
                    min_gain_on_cross=min_gain_resolved,
                    disable_cross_stop=disable_cross_stop,
                    disable_hard_stop=disable_hard_stop,
                    assert_no_distance=assert_no_distance,
                    near_relax=near_relax_flag,
                    near_radius=near_radius,
                    use_traj_rerank=rerank_cfg["enabled"],
                    rerank_cfg=rerank_cfg,
                )
        except StopIteration:
            break

        state = hypothesis.state
        if args.use_dedupe:
            baseline_metrics = env.evaluate_path(state, record=False)
            metrics = baseline_metrics
        else:
            metrics = env.evaluate_path(state)

        path_entries = list(state.path_entries)
        path_before = env.path_length(path_entries)
        path_after = path_before
        spl_before = metrics.get("spl", 0.0)
        spl_after = spl_before
        spl_delta = 0.0
        loops_removed = 0
        dedupe_stats: Optional[Dict[str, float]] = None

        if args.use_dedupe:
            distance_cache = env.distances.get(state.scan, {})

            def _distance_fn(a: Any, b: Any) -> float:
                return float(distance_cache.get(a, {}).get(b, float("inf")))

            original_lengths = [float(entry.get("step_length", 0.0)) for entry in path_entries]
            deduped_entries, dedup_lengths, dedupe_stats, kept_indices = dedupe_loops(
                path_entries,
                args.min_step_m,
                step_lengths=original_lengths,
                distance_fn=_distance_fn,
                enable_zigzag=args.use_zigzag,
            )
            path_after = sum(dedup_lengths)
            loops_removed = int(dedupe_stats.get("num_loops", 0)) if dedupe_stats else 0

            dedup_path = [state.path[idx] for idx in kept_indices]
            dedup_metrics = env.evaluate_path(state, trajectory=dedup_path, record=True)
            spl_after = dedup_metrics.get("spl", spl_before)
            spl_delta = spl_after - spl_before
            metrics = dedup_metrics
        mean_entropy = float(np.mean(hypothesis.entropies)) if hypothesis.entropies else 0.0

        enter_val = hypothesis.aux.get("enter_resolved")
        hard_val = hypothesis.aux.get("hard_resolved")
        row = {
            "instr_id": metrics.get("instr_id", f"episode_{episode_idx}"),
            "final_score": hypothesis.score,
            "SR": metrics.get("sr", 0.0),
            "SPL_before": spl_before,
            "SPL": metrics.get("spl", 0.0),
            "NE": metrics.get("nav_error", 0.0),
            "OSR": metrics.get("osr", 0.0),
            "path_len_before": path_before,
            "path_len_after": path_after,
            "SPL_after": spl_after,
            "SPL_delta": spl_delta,
            "loops_removed": loops_removed,
            "stop_distance": metrics.get("stop_distance", 0.0),
            "mean_entropy": mean_entropy,
            "stop_reason": hypothesis.aux.get("stop_reason", ""),
            "heuristic_combo": hypothesis.aux.get("heuristic_combo", ""),
            "dist_success": hypothesis.aux.get("dist_success", float("nan")),
            "prev_dist_success": hypothesis.aux.get("prev_dist_success", float("nan")),
            "dist_drop": hypothesis.aux.get("distance_delta", 0.0),
            "enter_resolved": "" if enter_val is None else enter_val,
            "hard_resolved": "" if hard_val is None else hard_val,
            "disable_cross": hypothesis.aux.get("disable_cross", 0),
            "disable_hard": hypothesis.aux.get("disable_hard", 0),
            "near_relax": hypothesis.aux.get("near_relax", 0),
            "near_radius": hypothesis.aux.get("near_radius", 0.0),
        }
        # append deliberation diagnostics if present
        if "delib_triggered" in hypothesis.aux or "delib_triggers" in hypothesis.aux:
            row.update(
                {
                    "delib_triggered": int(hypothesis.aux.get("delib_triggers", hypothesis.aux.get("delib_triggered", 0))),
                    "delib_applied": int(hypothesis.aux.get("delib_applies", hypothesis.aux.get("delib_applied", 0))),
                    "delib_chosen": int(hypothesis.aux.get("delib_chosen", -1)),
                    "delib_score_best": float(hypothesis.aux.get("delib_score_best", 0.0)),
                    "delib_score_greedy": float(hypothesis.aux.get("delib_score_greedy", 0.0)),
                    "delib_H_before": float(hypothesis.aux.get("delib_H_before", 0.0)),
                    "delib_H_after": float(hypothesis.aux.get("delib_H_after", 0.0)),
                    "delib_delta_progress": float(hypothesis.aux.get("delib_delta_progress", 0.0)),
                    "delib_panorama": int(hypothesis.aux.get("delib_panorama", 0)),
                    "delib_pano_k": int(hypothesis.aux.get("delib_pano_k", 0)),
                    "delib_pano_entropy": float(hypothesis.aux.get("delib_pano_entropy", 0.0)),
                    "delib_pano_delta_progress": float(hypothesis.aux.get("delib_pano_delta_progress", 0.0)),
                    "delib_pano_score": float(hypothesis.aux.get("delib_pano_score", 0.0)),
                    "delib_pano_score_greedy": float(hypothesis.aux.get("delib_pano_score_greedy", 0.0)),
                    "delib_pano_fuse": hypothesis.aux.get("delib_pano_fuse", ""),
                    "delib_pano_stop_prob": float(hypothesis.aux.get("delib_pano_stop_prob", 0.0)),
                    "delib_h": int(hypothesis.aux.get("delib_h", 0)),
                    "delib_topm": int(hypothesis.aux.get("delib_topm", 0)),
                    "delib_h1_delta_progress": float(
                        hypothesis.aux.get("delib_h1_delta_progress", hypothesis.aux.get("delib_delta_progress", 0.0))
                    ),
                    "delib_h2_delta_progress": float(
                        hypothesis.aux.get("delib_h2_delta_progress", hypothesis.aux.get("delib_delta_progress", 0.0))
                    ),
                    "delib_H_after1": float(hypothesis.aux.get("delib_H_after1", hypothesis.aux.get("delib_H_after", 0.0))),
                    "delib_H_after2": float(hypothesis.aux.get("delib_H_after2", hypothesis.aux.get("delib_H_after", 0.0))),
                    "delib_second_choice": int(hypothesis.aux.get("delib_second_choice", -1)),
                    "delib_early_stop": int(hypothesis.aux.get("delib_early_stop", 0)),
                    "delib_cooldown_left": int(hypothesis.aux.get("delib_cooldown_left", 0)),
                    "delib_used": int(hypothesis.aux.get("delib_used", 0)),
                    "delib_limit": int(hypothesis.aux.get("delib_limit", 0)),
                    "delib_topk": int(hypothesis.aux.get("delib_topk", 0)),
                    "delib_greedy_choice": int(hypothesis.aux.get("delib_greedy_choice", -1)),
                    "delib_applied_choice": int(hypothesis.aux.get("delib_applied_choice", -1)),
                    "delib_top1_changed": int(hypothesis.aux.get("delib_top1_changed", 0)),
                    "delib_exec_choice": int(hypothesis.aux.get("delib_exec_choice", -1)),
                    "delib_exec_matches_top1": int(hypothesis.aux.get("delib_exec_matches_top1", 0)),
                    "pose_hash_before": int(hypothesis.aux.get("pose_hash_before", 0)),
                    "pose_hash_after": int(hypothesis.aux.get("pose_hash_after", 0)),
                    "rng_hash_before": int(hypothesis.aux.get("rng_hash_before", 0)),
                    "rng_hash_after": int(hypothesis.aux.get("rng_hash_after", 0)),
                    "debug_total_steps": int(hypothesis.aux.get("debug_total_steps", 0)),
                    "debug_top1_changed_steps": int(hypothesis.aux.get("debug_top1_changed_steps", 0)),
                    "debug_exec_mismatch_steps": int(hypothesis.aux.get("debug_exec_mismatch_steps", 0)),
                    "debug_force_swap_applied": int(hypothesis.aux.get("debug_force_swap_applied", 0)),
                    "debug_stop_disabled": int(hypothesis.aux.get("debug_stop_disabled", 0)),
                    "debug_pose_mismatch": int(hypothesis.aux.get("debug_pose_mismatch", 0)),
                    "debug_rng_mismatch": int(hypothesis.aux.get("debug_rng_mismatch", 0)),
                }
            )
        if "rerank_used" in hypothesis.aux:
            for key in (
                "rerank_used",
                "rerank_topk",
                "rerank_worst_step",
                "rerank_H_before",
                "rerank_H_pano",
                "rerank_dprogress",
                "rerank_p_top1",
                "rerank_S_beam_top1",
                "rerank_S_final_top1",
                "rerank_chosen_idx",
                "rerank_eps_guard_hit",
                "rerank_beam_score_mean",
                "rerank_beam_score_std",
                "rerank_scale_C",
                "rerank_flip",
                "rerank_time_ms",
            ):
                row[key] = hypothesis.aux.get(key, 0)
            row["flip_attempted"] = int(hypothesis.aux.get("flip_attempted", row.get("rerank_flip", 0)))
            row["cvar_margin"] = float(hypothesis.aux.get("cvar_margin", 0.0))
            row["conf_threshold"] = float(hypothesis.aux.get("conf_threshold", 0.0))
            row["conf_alpha"] = float(hypothesis.aux.get("conf_alpha", 0.0))
            row["conf_mode"] = hypothesis.aux.get("conf_mode", "")
            row["conf_metric"] = hypothesis.aux.get("conf_metric", "")
            row["conf_pass"] = int(hypothesis.aux.get("conf_pass", 1))
        if "age_used" in hypothesis.aux:
            row.update(
                {
                    "age_used": int(hypothesis.aux.get("age_used", 0)),
                    "age_value": float(hypothesis.aux.get("age_value", 0.0)),
                    "age_tstar": int(hypothesis.aux.get("age_tstar", -1)),
                    "age_h_llm": float(hypothesis.aux.get("age_h_llm", 0.0)),
                    "age_s_clip": float(hypothesis.aux.get("age_s_clip", 0.0)),
                    "clip_backend": hypothesis.aux.get("clip_backend", "none"),
                    "clip_input_available": int(hypothesis.aux.get("clip_input_available", 0)),
                    "clip_score_calls": int(hypothesis.aux.get("clip_score_calls", 0)),
                    "clip_cache_hit_img": int(hypothesis.aux.get("clip_cache_hit_img", 0)),
                    "clip_cache_hit_txt": int(hypothesis.aux.get("clip_cache_hit_txt", 0)),
                    "llm_entropy_src": hypothesis.aux.get("llm_entropy_src", "action"),
                    "llm_entropy_norm": float(hypothesis.aux.get("llm_entropy_norm", 0.0)),
                }
            )
        if os.getenv("VLN_DEBUG") and episode_idx < 3:
            print(
                f"[summary-debug] instr={row['instr_id']} len_before={path_before:.3f}"
                f" len_after={path_after:.3f} steps={len(path_entries)}"
            )
            if os.getenv("VLN_DEBUG") == "2":
                print("  entries:", path_entries)
        rows.append(row)
        row_json = dict(row)
        row_json.update(
            {
                "entropy_series": list(hypothesis.aux.get("entropy_series", [])),
                "entropy_smooth_series": list(hypothesis.aux.get("entropy_smooth_series", [])),
                "progress_delta_series": list(hypothesis.aux.get("progress_delta_series", [])),
                "distance_delta_series": list(hypothesis.aux.get("distance_delta_series", [])),
                "distance_series": list(hypothesis.aux.get("distance_series", [])),
                "enter_resolved": row["enter_resolved"],
                "hard_resolved": row["hard_resolved"],
                "disable_cross": row["disable_cross"],
                "disable_hard": row["disable_hard"],
                "near_relax": row["near_relax"],
                "near_radius": row["near_radius"],
            }
        )
        rows_json.append(row_json)
        rerank_dump_entries = hypothesis.aux.pop("rerank_dump", None)
        if rerank_dump_entries and rerank_cfg.get("dump_path"):
            dump_path = rerank_cfg["dump_path"]
            os.makedirs(os.path.dirname(dump_path) or ".", exist_ok=True)
            with open(dump_path, "a", encoding="utf-8") as dump_file:
                for entry in rerank_dump_entries:
                    payload = dict(entry)
                    payload["instr_id"] = row["instr_id"]
                    payload["episode_idx"] = episode_idx
                    dump_file.write(json.dumps(payload) + "\n")
        episode_idx += 1
        if args.num_episodes is not None and episode_idx >= args.num_episodes:
            break

    if not rows:
        print("No episodes processed; check dataset split or configuration.")
        return

    csv_path = args.output_csv
    if not csv_path:
        csv_path = os.path.join("logs", "inference_log.csv")
    else:
        base_dir = os.path.dirname(csv_path)
        if base_dir and not os.path.exists(base_dir):
            os.makedirs(base_dir, exist_ok=True)

    if conformal_cfg["enabled"] and conformal_cfg["mode"] == "calibrate":
        margins = conformal_cfg.get("buffer", [])
        conf_path = conformal_cfg.get("path")
        if conf_path:
            os.makedirs(os.path.dirname(conf_path) or ".", exist_ok=True)
            if margins:
                thresh = float(np.quantile(margins, max(0.0, min(1.0, 1.0 - conformal_cfg["alpha"]))))
                if not math.isfinite(thresh):
                    thresh = 0.0
            else:
                thresh = 0.0
            payload = {
                "metric": conformal_cfg["metric"],
                "alpha": conformal_cfg["alpha"],
                "threshold": thresh,
                "n_flips": len(margins),
            }
            with open(conf_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            logger.info(
                "[conformal] wrote calibration to %s: threshold=%.6f, flips=%d",
                conf_path,
                thresh,
                len(margins),
            )
        else:
            logger.warning("[conformal] Calibration enabled but no --conf_path provided; skipping writeout.")

    _log_results(rows, csv_path)
    _print_markdown(rows)

    if args.log:
        log_dir = os.path.dirname(args.log)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(args.log, "w", encoding="utf-8") as f_jsonl:
            for row in rows_json:
                f_jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = env.summarize()
    if summary:
        print(
            "summary | episodes={count} sr={sr:.3f} spl={spl:.3f} ne={nav_error:.3f} osr={osr:.3f}".format(
                **summary
            )
        )


def _log_results(rows: List[Dict[str, Any]], csv_path: str) -> None:
    directory = os.path.dirname(csv_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    base_fields = [
        "instr_id",
        "final_score",
        "SR",
        "SPL",
        "SPL_before",
        "SPL_after",
        "SPL_delta",
        "NE",
        "OSR",
        "path_len_before",
        "path_len_after",
        "loops_removed",
        "stop_distance",
        "mean_entropy",
        "stop_reason",
        "heuristic_combo",
        "dist_success",
        "prev_dist_success",
        "dist_drop",
        "enter_resolved",
        "hard_resolved",
        "disable_cross",
        "disable_hard",
        "near_relax",
        "near_radius",
    ]
    fieldnames = list(base_fields)
    # add deliberation columns if present
    if any("delib_triggered" in row for row in rows):
        fieldnames.extend([
            "delib_triggered",
            "delib_applied",
            "delib_chosen",
            "delib_score_best",
            "delib_score_greedy",
            "delib_H_before",
            "delib_H_after",
            "delib_delta_progress",
            "delib_panorama",
            "delib_pano_k",
            "delib_pano_entropy",
            "delib_pano_delta_progress",
            "delib_pano_score",
            "delib_pano_score_greedy",
            "delib_pano_fuse",
            "delib_pano_stop_prob",
            "delib_h",
            "delib_topm",
            "delib_h1_delta_progress",
            "delib_h2_delta_progress",
            "delib_H_after1",
            "delib_H_after2",
            "delib_second_choice",
            "delib_early_stop",
            "delib_cooldown_left",
            "delib_used",
            "delib_limit",
            "delib_topk",
            "delib_greedy_choice",
            "delib_applied_choice",
            "delib_top1_changed",
            "delib_exec_choice",
            "delib_exec_matches_top1",
            "pose_hash_before",
            "pose_hash_after",
            "rng_hash_before",
            "rng_hash_after",
            "debug_total_steps",
            "debug_top1_changed_steps",
            "debug_exec_mismatch_steps",
            "debug_force_swap_applied",
            "debug_stop_disabled",
            "debug_pose_mismatch",
            "debug_rng_mismatch",
        ])
    if any("age_used" in row for row in rows):
        fieldnames.extend([
            "age_used",
            "age_value",
            "age_tstar",
            "age_h_llm",
            "age_s_clip",
            "clip_backend",
            "clip_input_available",
            "clip_score_calls",
            "clip_cache_hit_img",
            "clip_cache_hit_txt",
            "llm_entropy_src",
            "llm_entropy_norm",
        ])
    if any("rerank_used" in row for row in rows):
        fieldnames.extend([
            "rerank_used",
            "rerank_topk",
            "rerank_worst_step",
            "rerank_H_before",
            "rerank_H_pano",
            "rerank_dprogress",
            "rerank_p_top1",
            "rerank_S_beam_top1",
            "rerank_S_final_top1",
            "rerank_chosen_idx",
            "rerank_eps_guard_hit",
            "rerank_beam_score_mean",
            "rerank_beam_score_std",
            "rerank_scale_C",
            "rerank_flip",
            "rerank_time_ms",
            "flip_attempted",
            "cvar_margin",
            "conf_threshold",
            "conf_alpha",
            "conf_mode",
            "conf_metric",
            "conf_pass",
        ])
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _print_markdown(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return

    def _avg(key: str) -> float:
        vals = [float(row.get(key, 0.0)) for row in rows]
        return sum(vals) / len(vals) if vals else 0.0

    headers = [
        "count",
        "SR",
        "SPL",
        "SPL_before",
        "SPL_after",
        "SPL_delta",
        "NE",
        "OSR",
        "path_before",
        "path_after",
        "loops_removed",
        "entropy",
    ]
    values = [
        len(rows),
        _avg("SR"),
        _avg("SPL"),
        _avg("SPL_before"),
        _avg("SPL_after"),
        _avg("SPL_delta"),
        _avg("NE"),
        _avg("OSR"),
        _avg("path_len_before"),
        _avg("path_len_after"),
        _avg("loops_removed"),
        _avg("mean_entropy"),
    ]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "|" + "---|" * len(headers)
    value_line = "| " + " | ".join(
        f"{v:.4f}" if isinstance(v, float) else str(v) for v in values
    ) + " |"
    print(header_line)
    print(sep_line)
    print(value_line)


def _run_unit_tests(mode: str = "all") -> None:
    logging.basicConfig(level=logging.INFO)
    run_beam = mode in ("all", "beam")
    run_dedupe = mode in ("all", "dedupe")

    class ToyEnv:
        def __init__(self):
            self.graph = {
                ("S", 0): ("A", 1.5),
                ("S", 1): ("B", 2.0),
                ("A", 0): ("G", 1.0),
                ("B", 0): ("A", 1.0),
                ("B", 1): ("G", 1.0),
            }
            self.dist_map = {"S": 4.0, "A": 1.5, "B": 2.0, "G": 0.0}
            self.stop_idx = 2
            self.shortest = self.dist_map["S"]

        def reset(self):
            return {"node_id": "S"}

        def step(self, state, action):
            current_node = state["node_id"]
            if action == self.stop_idx:
                dist = self.dist_map[current_node]
                progress = 1.0 - dist / self.shortest
                meta = {
                    "step_length": 0.0,
                    "dist": dist,
                    "shortest_est": self.shortest,
                    "progress": progress,
                }
                next_state = {"node_id": current_node, "done": True}
                return next_state, meta

            key = (state["node_id"], action)
            next_node, travel = self.graph.get(key, (state["node_id"], 0.0))
            dist = self.dist_map.get(next_node, self.dist_map[current_node])
            progress = 1.0 - dist / self.shortest
            next_state = {"node_id": next_node}
            meta = {
                "step_length": travel,
                "dist": dist,
                "shortest_est": self.shortest,
                "progress": progress,
            }
            return next_state, meta

    class ToyModel:
        def __init__(self, stop_idx: int, shortest: float):
            self.stop_idx = stop_idx
            self.shortest = shortest

        def predict(self, state, apply_dropout=False):
            logits_map = {
                "S": np.array([1.0, 2.2, 0.2]),
                "A": np.array([2.3, -1.0, 0.4]),
                "B": np.array([0.5, 2.5, 0.1]),
                "G": np.array([-5.0, -5.0, 5.0]),
            }
            meta = {"stop_idx": self.stop_idx, "shortest_est": self.shortest}
            return logits_map[state["node_id"]], meta

    if run_beam:
        env = ToyEnv()
        model = ToyModel(env.stop_idx, env.shortest)
        score_fn = build_score_fn(beta=0.4, lambda_=0.1, loop_penalty=0.2)

        best = beam_decode(
            model,
            env,
            beam_k=2,
            alpha=0.7,
            max_steps=4,
            score_fn=score_fn,
        )
        assert best.node_path[-1] == "G"
        assert best.action_path[-1] == 2
        assert len(best.action_path) <= 3
        print("beam_decode unit test passed")

    if run_dedupe:
        sample_path = [
            {"node_id": "A", "step_length": 0.0},
            {"node_id": "B", "step_length": 1.0},
            {"node_id": "C", "step_length": 1.0},
            {"node_id": "B", "step_length": 1.0},
            {"node_id": "D", "step_length": 1.0},
        ]
        distance_table = {
            "A": {"B": 1.0, "C": 2.0, "D": 3.0},
            "B": {"A": 1.0, "C": 1.0, "D": 2.0},
            "C": {"A": 2.0, "B": 1.0, "D": 1.0},
            "D": {"A": 3.0, "B": 2.0, "C": 1.0},
            "X": {"Y": 0.4, "Z": 0.3},
            "Y": {"X": 0.4, "Z": 0.4},
            "Z": {"X": 0.3, "Y": 0.4},
        }

        def _dist(a: Any, b: Any) -> float:
            return float(distance_table.get(a, {}).get(b, float("inf")))

        pruned, lengths, stats, indices = dedupe_loops(
            sample_path,
            min_step_m=0.5,
            distance_fn=_dist,
            enable_zigzag=True,
        )
        before_seq = [entry["node_id"] for entry in sample_path]
        after_seq = [entry["node_id"] for entry in pruned]
        print(f"dedupe unit test: {before_seq} -> {after_seq}")
        assert after_seq == ["A", "B", "D"]
        assert math.isclose(stats["length_before"], 5.0)
        assert math.isclose(stats["length_after"], 3.0)
        assert indices == [0, 1, 4]
        backtrack_path = [
            {"node_id": "A", "step_length": 0.0},
            {"node_id": "B", "step_length": 0.1},
            {"node_id": "A", "step_length": 0.1},
        ]
        pruned2, lengths2, stats2, indices2 = dedupe_loops(
            backtrack_path,
            min_step_m=0.2,
            distance_fn=_dist,
            enable_zigzag=True,
        )
        print(
            "dedupe backtrack test:",
            [entry["node_id"] for entry in backtrack_path],
            "->",
            [entry["node_id"] for entry in pruned2],
        )
        assert [entry["node_id"] for entry in pruned2] == ["A"]
        assert math.isclose(stats2["length_before"], 2.0)
        assert stats2["num_loops"] >= 1
        assert indices2 == [0]

        zigzag_path = [
            {"node_id": "X", "step_length": 0.0},
            {"node_id": "Y", "step_length": 0.4},
            {"node_id": "Z", "step_length": 0.4},
        ]
        pruned3, lengths3, stats3, indices3 = dedupe_loops(
            zigzag_path,
            min_step_m=0.5,
            distance_fn=_dist,
            enable_zigzag=True,
        )
        assert [entry["node_id"] for entry in pruned3] == ["X", "Z"]
        assert math.isclose(stats3["length_after"], 0.3)
        assert indices3 == [0, 2]

if __name__ == "__main__":
    main()

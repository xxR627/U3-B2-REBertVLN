"""
Adapter helpers for piping DUET (or any external VLN backbone) trajectories
into the existing U3-B2 + S++ reranker.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from inference import Hypothesis, rerank_with_pano

CandidateDict = Dict[str, Any]
SUCCESS_THRESHOLD = 3.0


def _softmax(logits: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(logits), dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    arr -= arr.max()
    probs = np.exp(arr)
    denom = probs.sum()
    if denom <= 0:
        return np.ones_like(probs) / probs.size
    return probs / denom


def _entropy(probs: Sequence[float]) -> float:
    arr = np.asarray(list(probs), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    safe = np.clip(arr, 1e-12, None)
    return float(-np.sum(safe * np.log(safe)))


def _topk_indices(values: np.ndarray, k: int) -> List[int]:
    if values.size == 0:
        return []
    k = max(1, min(int(k), values.size))
    idx = np.argpartition(-values, k - 1)[:k]
    return idx.tolist()


def _make_step_record(
    step: Dict[str, Any],
    entropy: float,
    action_idx: int,
    step_index: int,
    probs: np.ndarray,
) -> Dict[str, Any]:
    stop_idx = int(step.get("stop_idx", probs.size - 1))
    candidate_ids = list(step.get("candidate_ids", []))
    record = {
        "state": step.get("state"),
        "entropy": float(entropy),
        "progress": float(step.get("progress", 0.0)),
        "dist_success": float(step.get("dist_success", float("inf"))),
        "stop_prob": float(probs[stop_idx]) if probs.size else 0.0,
        "action": int(action_idx),
        "step_index": int(step_index),
        "num_actions": int(probs.size),
        "p_top1_base": float(np.max(probs)) if probs.size else 0.0,
        "candidate_ids": candidate_ids,
        "state_id": step.get("state_id"),
        "scan_id": step.get("scan"),
    }
    return record


def _normalize_candidate(candidate: CandidateDict, idx: int, instr_id: Optional[str]) -> CandidateDict:
    cand = dict(candidate)
    cand.setdefault("instr_id", instr_id)
    cand.setdefault("actions", list(cand.get("action_path") or []))
    cand.setdefault("node_path", list(cand.get("node_path") or []))
    cand.setdefault("path_entries", list(cand.get("path_entries") or []))
    cand.setdefault("aux", {})
    cand["aux"] = dict(cand["aux"])
    cand["aux"].setdefault("candidate_rank", idx)
    steps = cand.get("steps")
    if steps and not cand.get("step_records"):
        step_records = []
        entropies = []
        for step_idx, step in enumerate(steps):
            logits = step.get("action_logits") or step.get("logits") or []
            probs = _softmax(logits)
            entropy = _entropy(probs)
            entropies.append(entropy)
            record = _make_step_record(step, entropy, int(step.get("action", step.get("exec_action", 0))), step_idx, probs)
            step_records.append(record)
        cand["step_records"] = step_records
        cand["step_entropies"] = entropies
    else:
        cand.setdefault("step_records", [])
        cand.setdefault("step_entropies", [rec.get("entropy", 0.0) for rec in cand["step_records"]])
    cand.setdefault("logprob", float(cand.get("sum_logprob", 0.0)))
    actions_len = max(len(cand["actions"]), 1)
    cand.setdefault("score", float(cand["logprob"]) / actions_len)
    if "path_len" not in cand:
        cand["path_len"] = float(sum(entry.get("step_length", 1.0) for entry in cand["path_entries"])) or float(actions_len)
    cand.setdefault("success", int(cand.get("success", 0)))
    cand.setdefault("final_state", cand.get("state"))
    return cand


def _build_candidates_from_steps(
    steps: List[Dict[str, Any]],
    beam_size: int,
    instr_id: Optional[str],
) -> List[CandidateDict]:
    if not steps:
        return []
    beams: List[CandidateDict] = [
        {
            "instr_id": instr_id,
            "actions": [],
            "logprob": 0.0,
            "score": 0.0,
            "node_path": [],
            "path_entries": [],
            "step_entropies": [],
            "step_records": [],
            "path_len": 0.0,
            "aux": {"candidate_rank": 0},
            "final_state": steps[0].get("state"),
            "success": 0,
        }
    ]
    for step_idx, step in enumerate(steps):
        logits = step.get("action_logits") or step.get("logits")
        if logits is None:
            continue
        probs = _softmax(logits)
        entropy = _entropy(probs)
        topk = _topk_indices(probs, beam_size)
        if not topk:
            topk = [int(np.argmax(probs))]
        next_beams: List[CandidateDict] = []
        for beam in beams:
            for action_idx in topk:
                new_beam = copy.deepcopy(beam)
                prob = float(probs[action_idx])
                new_beam["actions"].append(int(action_idx))
                new_beam["logprob"] += math.log(max(prob, 1e-9))
                new_beam["score"] = new_beam["logprob"] / max(len(new_beam["actions"]), 1)
                new_beam["node_path"].append(step.get("state_id"))
                entry = {
                    "node_id": step.get("state_id"),
                    "step_length": float(step.get("step_length", 1.0)),
                }
                new_beam["path_entries"].append(entry)
                new_beam["path_len"] += float(entry["step_length"])
                record = _make_step_record(step, entropy, action_idx, len(new_beam["actions"]) - 1, probs)
                new_beam["step_records"].append(record)
                new_beam["step_entropies"].append(entropy)
                new_beam["final_state"] = step.get("state")
                next_beams.append(new_beam)
        if not next_beams:
            break
        next_beams.sort(key=lambda c: c["logprob"], reverse=True)
        beams = next_beams[:beam_size]
    for idx, cand in enumerate(beams):
        cand["aux"]["candidate_rank"] = idx
        cand["instr_id"] = cand.get("instr_id", instr_id)
        cand["success"] = int(steps[-1].get("success", cand.get("success", 0)))
    return beams


def duet_to_candidates(duet_run_output: Any, beam_size: int = 5) -> List[CandidateDict]:
    """
    Convert DUET raw decode output into candidate dictionaries understood by the reranker.

    Args:
        duet_run_output: Either a dict containing ``candidates`` or a flat list of per-step dicts.
        beam_size: Maximum number of candidates to return/emulate.
    """
    if duet_run_output is None:
        return []
    instr_id = None
    if isinstance(duet_run_output, dict):
        instr_id = duet_run_output.get("instr_id")
        if "candidates" in duet_run_output:
            raw = duet_run_output["candidates"]
            return [
                _normalize_candidate(raw[idx], idx, instr_id)
                for idx in range(min(len(raw), max(1, beam_size)))
            ]
        steps = duet_run_output.get("trajectory") or duet_run_output.get("traj") or duet_run_output.get("steps")
    else:
        steps = duet_run_output
    if not isinstance(steps, list):
        return []
    return _build_candidates_from_steps(steps, beam_size, instr_id)


def _candidate_to_hypothesis(candidate: CandidateDict) -> Hypothesis:
    actions = list(candidate.get("actions", []))
    node_path = list(candidate.get("node_path", [])) or [candidate.get("start_node", "__start__")]
    path_entries = [dict(entry) for entry in candidate.get("path_entries", [])]
    aux = dict(candidate.get("aux", {}))
    aux.setdefault("instr_id", candidate.get("instr_id"))
    hyp = Hypothesis(
        node_path=node_path,
        action_path=actions,
        sum_logprob=float(candidate.get("logprob", 0.0)),
        length=len(actions),
        score=float(candidate.get("score", candidate.get("logprob", 0.0))),
        state=candidate.get("final_state"),
        path_len=float(candidate.get("path_len", len(actions))),
        path_entries=path_entries,
        aux=aux,
        finished=True,
        entropies=list(candidate.get("step_entropies", [])),
        visited=set(node_path),
        step_records=[dict(rec) for rec in candidate.get("step_records", [])],
    )
    return hyp


def apply_conformal_guard(
    score_margin: float,
    threshold: Optional[float],
    baseline: Hypothesis,
    reranked: Hypothesis,
) -> Tuple[Hypothesis, bool]:
    """
    Guard a rerank flip with a conformal threshold.
    Returns (selected_hypothesis, pass_flag).
    """
    if threshold is None:
        return reranked, True
    if not math.isfinite(score_margin) or score_margin <= threshold:
        return baseline, False
    return reranked, True


def _resolve_conf_threshold(table: Optional[Dict[str, Any]], alpha: float) -> Optional[float]:
    if not table:
        return None
    if "threshold" in table and ("alpha" not in table or float(table.get("alpha", alpha)) == float(alpha)):
        return float(table["threshold"])
    key_alpha = str(alpha)
    if key_alpha in table:
        return float(table[key_alpha])
    if alpha in table:
        return float(table[alpha])
    return None


def run_duet_with_rerank(
    duet_model: Any,
    env: Any,
    instr_batch: Iterable[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Decode DUET, convert to candidates, apply U3-B2 + optional S++ guard.
    """
    beam_size = int(cfg.get("beam", 5))
    use_conformal = bool(cfg.get("use_conformal", False))
    rerank_cfg = copy.deepcopy(cfg.get("rerank_cfg", {}))
    rerank_cfg.setdefault("topk", beam_size)
    rerank_cfg.setdefault("conformal", {"enabled": False})
    conf_table = cfg.get("conformal_table")
    conf_alpha = float(cfg.get("conf_alpha", 0.10))
    conf_threshold = _resolve_conf_threshold(conf_table, conf_alpha) if use_conformal else None
    rerank_dump_path = cfg.get("dump_path")
    if rerank_dump_path:
        rerank_cfg["dump_path"] = rerank_dump_path

    results: List[Dict[str, Any]] = []
    max_steps = int(cfg.get("max_steps", 35))
    for item in instr_batch:
        instr_id = item.get("instr_id") or item.get("instruction_id")
        if not instr_id:
            continue
        cand_dicts: List[CandidateDict] = []
        decode_time = 0.0

        base_start = time.perf_counter()
        base_dec = duet_model.decode(
            item,
            beam_size=beam_size,
            max_steps=max_steps,
            tag="base",
        )
        base_elapsed = time.perf_counter() - base_start
        decode_time += base_elapsed
        base_candidate = base_dec.get("candidate")
        if not base_candidate:
            continue
        cand_dicts.append(base_candidate)
        steps = base_dec.get("steps") or base_candidate.get("steps") or []
        override_plan = _select_override_plan_from_steps(steps)

        alt_elapsed = 0.0
        if override_plan:
            alt_start = time.perf_counter()
            alt_dec = duet_model.decode(
                item,
                beam_size=beam_size,
                max_steps=max_steps,
                override=override_plan,
                tag="alt",
            )
            alt_elapsed = time.perf_counter() - alt_start
            decode_time += alt_elapsed
            alt_candidate = alt_dec.get("candidate")
            if alt_candidate:
                alt_candidate.setdefault("aux", {})
                alt_candidate["aux"] = dict(alt_candidate["aux"])
                alt_candidate["aux"]["source"] = "alt"
                cand_dicts.append(alt_candidate)

        normalized = [
            _normalize_candidate(cand_dicts[idx], idx, instr_id) for idx in range(len(cand_dicts))
        ]
        candidates = [_candidate_to_hypothesis(c) for c in normalized]
        meta_by_hyp = {id(hyp): cand for hyp, cand in zip(candidates, normalized)}
        baseline = candidates[0]
        rerank_time = 0.0
        rerank_info: Dict[str, Any]
        rerank_dump: List[Dict[str, Any]] = []
        if cfg.get("use_rerank", True) and len(candidates) > 1:
            rerank_start = time.perf_counter()
            chosen_hyp, rerank_info, rerank_dump = rerank_with_pano(duet_model, env, candidates, rerank_cfg)
            rerank_time = time.perf_counter() - rerank_start
            if rerank_dump:
                chosen_hyp.aux["rerank_dump"] = rerank_dump
        else:
            chosen_hyp = baseline
            rerank_info = {
                "rerank_used": 0,
                "rerank_flip": 0,
                "rerank_time_ms": 0.0,
                "rerank_beam_score_mean": float(baseline.score),
                "rerank_beam_score_std": 0.0,
                "rerank_scale_C": 1.0,
                "cvar_margin": 0.0,
                "score_margin": 0.0,
                "spp_score": 0.0,
            }

        margin = float(rerank_info.get("cvar_margin", 0.0))
        conf_pass = True
        conf_used = 0
        if use_conformal and rerank_info.get("rerank_flip"):
            conf_used = 1
            chosen_hyp, conf_pass = apply_conformal_guard(margin, conf_threshold, baseline, chosen_hyp)
            rerank_info["rerank_flip"] = int(conf_pass and rerank_info.get("rerank_flip", 0))
        rerank_info["conf_pass"] = int(conf_pass)
        rerank_info["conf_threshold"] = float(conf_threshold or 0.0)
        rerank_info["conf_alpha"] = conf_alpha
        rerank_info["conf_mode"] = "apply" if use_conformal else "disabled"

        baseline_meta = meta_by_hyp.get(id(baseline), {"success": 0, "ne": float("inf")})
        chosen_meta = meta_by_hyp.get(id(chosen_hyp), baseline_meta)
        baseline_sr = int(baseline_meta.get("success", 0))
        final_sr = int(chosen_meta.get("success", baseline_sr))
        flip_is_good = 0
        if rerank_info.get("rerank_flip"):
            flip_is_good = int(final_sr >= baseline_sr)

        runtime_x = 1.0 + (rerank_time / max(decode_time, 1e-6)) if decode_time > 0 else 1.0
        log_record = {
            "instr_id": instr_id,
            "duet_baseline_sr": baseline_sr,
            "duet_time_ms": decode_time * 1000.0,
            "duet_time_base_ms": base_elapsed * 1000.0,
            "duet_time_alt_ms": alt_elapsed * 1000.0,
            "rerank_time_ms": rerank_time * 1000.0,
            "runtime_x": runtime_x,
            "rerank_used": int(bool(rerank_info.get("rerank_used", 0))),
            "rerank_flip": int(rerank_info.get("rerank_flip", 0)),
            "conformal_used": conf_used,
            "conf_pass": int(conf_pass),
            "flip_is_good": flip_is_good,
            "final_sr": final_sr,
            "cvar_margin": margin,
            "score_margin": float(rerank_info.get("score_margin", margin)),
            "spp_score": float(rerank_info.get("spp_score", margin)),
            "conf_threshold": float(conf_threshold or 0.0),
            "duet_ne": float(baseline_meta.get("ne", float("inf"))),
            "final_ne": float(chosen_meta.get("ne", float("inf"))),
            "override_used": int(override_plan is not None),
            "override_t": int(override_plan["t"]) if override_plan else -1,
            "override_a": int(override_plan["a"]) if override_plan else -1,
        }
        results.append(
            {
                "final_traj": chosen_hyp,
                "rerank_info": rerank_info,
                "baseline": baseline,
                "log_record": log_record,
            }
        )
    return results

def _distance_lookup(env: Any):
    if hasattr(env, "distances"):
        return env.distances
    base = getattr(env, "r2r_env", None)
    if base is not None and hasattr(base, "distances"):
        return base.distances
    raise AttributeError("Environment does not expose distance lookup")


def _final_viewpoint(candidate: CandidateDict) -> Optional[str]:
    node_path = candidate.get("node_path") or []
    if node_path:
        return node_path[-1]
    records = candidate.get("step_records") or []
    if records:
        return records[-1].get("state_id")
    return None


def _attach_metrics(
    candidates: List[CandidateDict],
    env: Any,
    item: Dict[str, Any],
) -> None:
    distances = _distance_lookup(env)
    scan = item.get("scan")
    goal = item.get("path", [])[-1] if item.get("path") else None
    if not scan or not goal:
        return
    for cand in candidates:
        pred = _final_viewpoint(cand) or goal
        ne = float("inf")
        if scan in distances and pred in distances[scan] and goal in distances[scan][pred]:
            ne = float(distances[scan][pred][goal])
        success = int(math.isfinite(ne) and ne <= SUCCESS_THRESHOLD)
        cand["ne"] = ne
        cand["success"] = success
def _select_override_plan_from_steps(steps: Sequence[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    best_idx = -1
    best_entropy = float("-inf")
    best_logits: Optional[np.ndarray] = None
    for idx, step in enumerate(steps or []):
        logits = step.get("action_logits")
        if logits is None:
            continue
        entropy = float(step.get("entropy", 0.0))
        if entropy > best_entropy:
            best_entropy = entropy
            best_idx = idx
            best_logits = np.asarray(logits, dtype=np.float64)
    if best_idx < 0 or best_logits is None or best_logits.size == 0:
        return None
    order = np.argsort(-best_logits)
    if order.size < 2:
        return None
    top1 = int(order[0])
    alt_idx = int(order[1])
    if alt_idx == top1 and order.size > 2:
        alt_idx = int(order[2])
    if alt_idx == top1:
        return None
    return {"t": int(best_idx), "a": int(alt_idx)}

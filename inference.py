"""Generic beam-search inference shim for VLN agents."""

from __future__ import annotations

import argparse
import csv
import math
import heapq
import itertools
import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


logger = logging.getLogger(__name__)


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


def dedupe_loops(path: Sequence[Dict[str, Any]], min_step_m: float) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Remove loops and short backtracks from a path.

    Args:
        path: sequence of dict-like entries containing ``node_id`` and
            optionally ``step_length``.
        min_step_m: maximum step length treated as negligible when folding
            A->B->A oscillations.

    Returns:
        (pruned_path, stats) where stats includes ``length_before``,
        ``length_after`` and ``num_loops``.
    """

    if not path:
        return [], {"length_before": 0.0, "length_after": 0.0, "num_loops": 0}

    def _node(entry: Dict[str, Any]) -> Any:
        for key in ("node_id", "viewpoint", "viewpointId"):
            if key in entry:
                return entry[key]
        return entry

    total_before = float(sum(entry.get("step_length", 0.0) for entry in path))
    visited: Dict[Any, int] = {}
    pruned: List[Dict[str, Any]] = []
    loop_count = 0

    for entry in path:
        node = _node(entry)
        if node in visited:
            loop_count += 1
            idx = visited[node]
            pruned = pruned[: idx + 1]
            visited = {n: i for n, i in visited.items() if i <= idx}
            continue
        visited[node] = len(pruned)
        pruned.append(dict(entry))

    collapsed: List[Dict[str, Any]] = []
    for entry in pruned:
        node = _node(entry)
        if len(collapsed) >= 2 and _node(collapsed[-2]) == node:
            if entry.get("step_length", 0.0) < min_step_m:
                loop_count += 1
                collapsed.pop()  # drop the middle point
                continue
        collapsed.append(entry)

    total_after = float(sum(entry.get("step_length", 0.0) for entry in collapsed))
    stats = {
        "length_before": total_before,
        "length_after": total_after,
        "num_loops": loop_count,
    }
    return collapsed, stats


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


def should_stop(state: Dict[str, Any], p_stop: float, H_hi: float, d_min: float, max_steps: int) -> bool:
    """Heuristic STOP decision with logging.

    Args:
        state: dict containing ``probs`` (ndarray), ``stop_idx`` (int),
            ``step`` (int), ``dist`` (float), optionally ``entropy`` and
            ``progress_delta``.
        p_stop: stop probability threshold.
        H_hi: entropy threshold.
        d_min: minimum progress delta regarded as meaningful.
        max_steps: absolute step ceiling.
    """

    probs = np.asarray(state.get("probs", []), dtype=np.float64)
    if probs.size == 0:
        return False

    step = int(state.get("step", 0))
    stop_idx = int(state.get("stop_idx", probs.size - 1))
    stop_prob_hat = float(state.get("stop_prob", probs[min(stop_idx, probs.size - 1)]))
    entropy = float(state.get("entropy", -np.sum(probs * np.log(probs + 1e-9))))
    progress_delta = float(state.get("progress_delta", 0.0))
    dist = float(state.get("dist", state.get("distance", float("inf"))))

    reason: List[str] = []

    if stop_prob_hat >= p_stop and (entropy >= H_hi or progress_delta <= d_min):
        reason.append("prob")
    if dist <= 3.0:
        reason.append("distance")
    if step >= max_steps:
        reason.append("max_steps")

    if reason:
        logger.info(
            "[STOP] step=%d dist=%.3f prob=%.3f entropy=%.3f dprog=%.3f reason=%s",
            step,
            dist,
            stop_prob_hat,
            entropy,
            progress_delta,
            "+".join(reason),
        )
        return True

    return False


def uncertainty_step(
    context: Dict[str, Any],
    mc_N: int,
    topk: int,
    probe_len: int,
    H_low: float,
) -> Tuple[Optional[int], np.ndarray, float]:
    """Monte-Carlo dropout probing to mitigate high-entropy decisions."""

    model = context["model"]
    env = context["env"]
    base_state = context["state"]
    base_probs = np.asarray(context.get("probs"), dtype=np.float64)
    if base_probs.size == 0:
        raise ValueError("context must include non-empty 'probs'")
    base_entropy = float(context.get("entropy", -np.sum(base_probs * np.log(base_probs + 1e-9))))

    samples = [base_probs]
    entropies = [base_entropy]
    for _ in range(max(0, mc_N)):
        sample_state = _clone_state(env, base_state)
        logits_s, _ = model.predict(sample_state, apply_dropout=True)
        probs_s = _softmax(logits_s)
        samples.append(probs_s)
        entropies.append(float(-np.sum(probs_s * np.log(probs_s + 1e-9))))

    mean_probs = np.mean(samples, axis=0)
    mean_probs = mean_probs / mean_probs.sum() if mean_probs.sum() > 0 else np.ones_like(mean_probs) / mean_probs.size
    mean_entropy = float(np.mean(entropies))

    if mean_entropy <= H_low:
        return int(np.argmax(mean_probs)), mean_probs, mean_entropy

    k = max(1, min(topk, mean_probs.size))
    alpha = float(context.get("alpha", 1.0))
    top_indices = np.argsort(-mean_probs)[:k]
    best_score = -float("inf")
    best_action: Optional[int] = None

    for action in top_indices:
        branch_state = _clone_state(env, base_state)
        total_logprob = math.log(mean_probs[int(action)] + 1e-9)
        total_progress = 0.0
        length = 1

        branch_state, meta = _env_step(env, branch_state, int(action))
        total_progress += float(meta.get("progress", 0.0))

        for _ in range(max(1, probe_len) - 1):
            logits_next, _ = model.predict(branch_state, apply_dropout=False)
            probs_next = _softmax(logits_next)
            sampled = int(np.random.choice(len(probs_next), p=probs_next))
            total_logprob += math.log(probs_next[sampled] + 1e-9)
            branch_state, meta = _env_step(env, branch_state, sampled)
            total_progress += float(meta.get("progress", 0.0))
            length += 1

        score = total_logprob / (max(1, length) ** alpha) + total_progress
        if score > best_score:
            best_score = score
            best_action = int(action)

    return best_action, mean_probs, mean_entropy


def beam_decode(
    model: Any,
    env: Any,
    beam_k: int,
    alpha: float,
    lambda_: float,
    loop_penalty: float,
    max_steps: int,
    *,
    use_smartstop: bool,
    p_stop: float,
    H_hi: float,
    d_min: float,
    use_uncertainty: bool,
    mc_N: int,
    topk: int,
    probe_len: int,
    H_low: float,
) -> Hypothesis:
    """Beam-search decoder.

    Args:
        model: navigation policy with ``predict(state, apply_dropout=False)``.
        env: environment exposing ``reset()`` and ``step(state, action)``.
        beam_k: beam width (>=1).
        alpha: length-normalisation exponent.
        lambda_: detour penalty weight.
        loop_penalty: penalty applied when revisiting a node (<=0 forbids).
        max_steps: maximum decoding steps.
        use_smartstop: enable improved stop heuristic.
        p_stop: probability threshold for STOP.
        H_hi: entropy threshold.
        d_min: minimum acceptable progress delta.
        use_uncertainty: enable MC-dropout probing for high-entropy states.
        mc_N: number of MC samples.
        topk: candidate pool size when exploring uncertain actions.
        probe_len: short rollout length for uncertainty probing.
        H_low: entropy threshold for accepting the mean argmax.

    Returns:
        Best hypothesis according to the scoring rule.
    """

    if beam_k < 1:
        raise ValueError("beam_k must be >= 1")

    state0 = env.reset()
    logits0, meta0 = model.predict(state0, apply_dropout=False)
    stop_idx = meta0.get("stop_idx", len(logits0) - 1)
    node0 = _get_node_id(state0, meta0)

    root = Hypothesis(
        node_path=[node0],
        action_path=[],
        sum_logprob=0.0,
        length=0,
        score=0.0,
        state=state0,
        path_len=0.0,
        path_entries=[{"node_id": node0, "step_length": 0.0}],
        aux={"shortest_est": meta0.get("shortest_est")},
        finished=False,
    )

    counter = itertools.count()
    heap: List[Tuple[float, int, Hypothesis]] = []
    heapq.heappush(heap, (-root.score, next(counter), root))
    finished: List[Hypothesis] = []

    steps = 0
    while heap and steps < max_steps:
        steps += 1
        active: List[Hypothesis] = []
        for _ in range(min(beam_k, len(heap))):
            _, _, hyp = heapq.heappop(heap)
            active.append(hyp)

        all_finished = True
        next_heap: List[Tuple[float, int, Hypothesis]] = []

        for hyp in active:
            if hyp.finished:
                finished.append(hyp)
                continue

            all_finished = False

            logits, meta = model.predict(hyp.state, apply_dropout=False)
            probs = _softmax(logits)
            entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
            stop_idx = meta.get("stop_idx", len(probs) - 1)

            preferred_action: Optional[int] = None
            if use_uncertainty:
                context = {
                    "model": model,
                    "env": env,
                    "state": hyp.state,
                    "probs": probs,
                    "entropy": entropy,
                    "alpha": alpha,
                }
                preferred_action, probs, entropy = uncertainty_step(
                    context,
                    mc_N=mc_N,
                    topk=topk,
                    probe_len=probe_len,
                    H_low=H_low,
                )

            if preferred_action is not None:
                top_actions = np.array([preferred_action])
            else:
                top_actions = np.argsort(-probs)[:beam_k]

            for action in top_actions:
                logp = math.log(probs[int(action)] + 1e-9)
                next_state, transition = _env_step(env, hyp.state, int(action))
                transition = transition or {}
                next_node = _get_node_id(next_state, transition)
                next_len = hyp.length + 1
                sum_logprob = hyp.sum_logprob + logp
                base_score = sum_logprob / (max(1, next_len) ** alpha)

                if next_node in hyp.node_path:
                    if loop_penalty <= 0:
                        continue
                    base_score -= loop_penalty

                step_len = float(transition.get("step_length", 1.0))
                path_len = hyp.path_len + step_len
                shortest_est = transition.get("shortest_est", hyp.aux.get("shortest_est"))
                if shortest_est:
                    detour_ratio = path_len / max(shortest_est, 1e-6)
                    base_score -= lambda_ * detour_ratio

                dist = transition.get("dist", transition.get("distance", float("inf")))
                current_progress = transition.get("progress", hyp.aux.get("progress", 0.0))
                prev_progress = hyp.aux.get("progress", current_progress)
                progress_delta = current_progress - prev_progress
                transition["progress"] = current_progress
                transition["progress_delta"] = progress_delta

                stop_state = {
                    "probs": probs,
                    "stop_idx": stop_idx,
                    "step": next_len,
                    "dist": dist,
                    "progress_delta": progress_delta,
                    "entropy": entropy,
                    "stop_prob": float(probs[int(stop_idx)]),
                }

                if use_smartstop and int(action) == stop_idx:
                    finished_here = should_stop(stop_state, p_stop, H_hi, d_min, max_steps)
                else:
                    finished_here = int(action) == stop_idx and dist <= 3.0

                child = Hypothesis(
                    node_path=hyp.node_path + [next_node],
                    action_path=hyp.action_path + [int(action)],
                    sum_logprob=sum_logprob,
                    length=next_len,
                    score=base_score,
                    state=next_state,
                    path_len=path_len,
                    path_entries=hyp.path_entries + [{"node_id": next_node, "step_length": step_len}],
                    aux={
                        "shortest_est": shortest_est,
                        "dist": dist,
                        "stop_idx": stop_idx,
                        "progress": current_progress,
                    },
                    finished=finished_here,
                )

                heapq.heappush(next_heap, (-child.score, next(counter), child))

        if all_finished and not next_heap:
            break

        if not next_heap:
            break

        heap = []
        for _ in range(min(beam_k, len(next_heap))):
            heap.append(heapq.heappop(next_heap))
        heapq.heapify(heap)

    if heap:
        for _, _, hyp in heap:
            if hyp.finished:
                finished.append(hyp)

    candidates = finished if finished else [item[2] for item in heap] if heap else [root]
    best = max(candidates, key=lambda h: h.score)
    return best


def greedy_decode(
    model: Any,
    env: Any,
    max_steps: int,
    *,
    use_smartstop: bool,
    p_stop: float,
    H_hi: float,
    d_min: float,
    use_uncertainty: bool,
    mc_N: int,
    topk: int,
    probe_len: int,
    H_low: float,
) -> Hypothesis:
    return beam_decode(
        model,
        env,
        beam_k=1,
        alpha=1.0,
        lambda_=0.0,
        loop_penalty=0.0,
        max_steps=max_steps,
        use_smartstop=use_smartstop,
        p_stop=p_stop,
        H_hi=H_hi,
        d_min=d_min,
        use_uncertainty=use_uncertainty,
        mc_N=mc_N,
        topk=topk,
        probe_len=probe_len,
        H_low=H_low,
    )


def _load_adapter():
    try:
        from . import inference_adapter as adapter  # type: ignore
    except ImportError:
        import inference_adapter as adapter  # type: ignore
    return adapter


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="VLN inference runner")
    parser.add_argument("--mode", choices=["greedy", "beam"], default="beam")
    parser.add_argument("--beam_k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.05)
    parser.add_argument("--loop_penalty", type=float, default=1.0)
    parser.add_argument("--use_dedupe", action="store_true")
    parser.add_argument("--min_step_m", type=float, default=0.2)
    parser.add_argument("--use_smartstop", action="store_true")
    parser.add_argument("--p_stop", type=float, default=0.5)
    parser.add_argument("--H_hi", type=float, default=1.5)
    parser.add_argument("--d_min", type=float, default=0.0)
    parser.add_argument("--use_uncertainty", action="store_true")
    parser.add_argument("--mc_N", type=int, default=4)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--probe_len", type=int, default=2)
    parser.add_argument("--H_low", type=float, default=1.0)
    parser.add_argument("--split", type=str, default="val_seen")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--output_csv", type=str, default="logs/inference_log.csv")
    parser.add_argument("--run_tests", action="store_true")
    args = parser.parse_args(argv)

    if args.run_tests:
        _run_unit_tests()
        return

    logging.basicConfig(level=logging.INFO)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    adapter = _load_adapter()
    model, env = adapter.build_model_and_env(args)

    rows: List[Dict[str, Any]] = []
    episode_idx = 0
    while True:
        try:
            if args.mode == "greedy":
                hypothesis = greedy_decode(
                    model,
                    env,
                    max_steps=args.max_steps,
                    use_smartstop=args.use_smartstop,
                    p_stop=args.p_stop,
                    H_hi=args.H_hi,
                    d_min=args.d_min,
                    use_uncertainty=args.use_uncertainty,
                    mc_N=args.mc_N,
                    topk=args.topk,
                    probe_len=args.probe_len,
                    H_low=args.H_low,
                )
            else:
                hypothesis = beam_decode(
                    model,
                    env,
                    beam_k=args.beam_k,
                    alpha=args.alpha,
                    lambda_=args.lambda_,
                    loop_penalty=args.loop_penalty,
                    max_steps=args.max_steps,
                    use_smartstop=args.use_smartstop,
                    p_stop=args.p_stop,
                    H_hi=args.H_hi,
                    d_min=args.d_min,
                    use_uncertainty=args.use_uncertainty,
                    mc_N=args.mc_N,
                    topk=args.topk,
                    probe_len=args.probe_len,
                    H_low=args.H_low,
                )
        except StopIteration:
            break

        state = hypothesis.state
        metrics = env.evaluate_path(state)

        path_entries = hypothesis.path_entries
        dedupe_stats = None
        deduped_entries = path_entries
        if args.use_dedupe:
            deduped_entries, dedupe_stats = dedupe_loops(path_entries, args.min_step_m)

        path_before = env.path_length(path_entries)
        path_after = env.path_length(deduped_entries)
        mean_entropy = 0.0

        row = {
            "instr_id": metrics.get("instr_id", f"episode_{episode_idx}"),
            "final_score": hypothesis.score,
            "SR": metrics.get("sr", 0.0),
            "SPL": metrics.get("spl", 0.0),
            "NE": metrics.get("nav_error", 0.0),
            "OSR": metrics.get("osr", 0.0),
            "path_len_before": path_before,
            "path_len_after": path_after,
            "stop_distance": metrics.get("stop_distance", 0.0),
            "mean_entropy": mean_entropy,
        }
        rows.append(row)
        episode_idx += 1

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

    _log_results(rows, csv_path)
    _print_markdown(rows)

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
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "instr_id",
                "final_score",
                "SR",
                "SPL",
                "NE",
                "OSR",
                "path_len_before",
                "path_len_after",
                "stop_distance",
                "mean_entropy",
            ],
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

    headers = ["count", "SR", "SPL", "NE", "OSR", "path_before", "path_after", "entropy"]
    values = [
        len(rows),
        _avg("SR"),
        _avg("SPL"),
        _avg("NE"),
        _avg("OSR"),
        _avg("path_len_before"),
        _avg("path_len_after"),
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


def _run_unit_tests() -> None:
    logging.basicConfig(level=logging.INFO)
    class ToyEnv:
        def __init__(self):
            self.graph = {
                ("S", 0): ("A", 1.0, 4.0),
                ("S", 1): ("B", 1.0, 2.5),
                ("A", 2): ("G", 0.0, 0.0),
                ("B", 0): ("A", 1.0, 4.0),
                ("B", 2): ("G", 0.0, 0.0),
            }

        def reset(self):
            return {"node_id": "S"}

        def step(self, state, action):
            key = (state["node_id"], action)
            next_node, travel, dist = self.graph.get(key, (state["node_id"], 1.0, 10.0))
            next_state = {"node_id": next_node}
            meta = {"step_length": travel, "dist": dist, "shortest_est": 2.0}
            return next_state, meta

    class ToyModel:
        def predict(self, state, apply_dropout=False):
            logits_map = {
                "S": np.array([1.5, 2.0, 0.1]),
                "A": np.array([0.1, 0.2, 3.0]),
                "B": np.array([2.5, 0.1, 1.5]),
                "G": np.array([0.0, 0.0, 5.0]),
            }
            meta = {"stop_idx": 2, "shortest_est": 2.0}
            return logits_map[state["node_id"]], meta

    env = ToyEnv()
    model = ToyModel()

    best = beam_decode(
        model,
        env,
        beam_k=2,
        alpha=0.7,
        lambda_=0.1,
        loop_penalty=1.0,
        max_steps=3,
        use_smartstop=True,
        p_stop=0.5,
        H_hi=1.0,
        d_min=0.0,
        use_uncertainty=False,
        mc_N=0,
        topk=2,
        probe_len=2,
        H_low=0.5,
    )
    assert best.node_path[-1] == "G"
    assert best.action_path[-1] == 2
    assert len(best.action_path) <= 3
    context = {
        "model": model,
        "env": env,
        "state": env.reset(),
        "probs": _softmax(np.array([1.5, 2.0, 0.1])),
        "entropy": 0.5,
        "alpha": 1.0,
    }
    action_choice, _, _ = uncertainty_step(context, mc_N=0, topk=2, probe_len=2, H_low=0.8)
    assert action_choice == 1
    sample_path = [
        {"node_id": "A", "step_length": 0.0},
        {"node_id": "B", "step_length": 1.0},
        {"node_id": "C", "step_length": 1.0},
        {"node_id": "B", "step_length": 1.0},
        {"node_id": "D", "step_length": 1.0},
    ]
    pruned, stats = dedupe_loops(sample_path, min_step_m=0.5)
    assert [entry["node_id"] for entry in pruned] == ["A", "B", "D"]
    assert math.isclose(stats["length_before"], 4.0)
    assert math.isclose(stats["length_after"], 2.0)
    backtrack_path = [
        {"node_id": "A", "step_length": 0.0},
        {"node_id": "B", "step_length": 0.1},
        {"node_id": "A", "step_length": 0.1},
    ]
    pruned2, stats2 = dedupe_loops(backtrack_path, min_step_m=0.2)
    assert [entry["node_id"] for entry in pruned2] == ["A"]
    assert stats2["num_loops"] >= 1
    print("beam_decode unit test passed")


if __name__ == "__main__":
    main()

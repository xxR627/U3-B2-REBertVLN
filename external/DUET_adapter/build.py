"""
Minimal DUET builder wrapper to interop with adapters.duet_adapter.

This wrapper uses DUET's own dataset and agent to decode one instruction at a
time and returns the per-step trace we patched into DUET (details['_step_trace']).

Note:
- This expects you have DUET's R2R features prepared as required by
  external/DUET/map_nav_src/r2r/parser.py (defaults to vitbase hdf5).
- We patched DUET (r2r/agent.py) to record step-wise action logits into
  traj['details']['_step_trace'] so we can convert them to reranker candidates.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import importlib
import os
import sys
import types
import numpy as np
import copy
import math

if not hasattr(np, "bool"):
    np.bool = np.bool_  # type: ignore[attr-defined]


def _softmax_np(logits: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(logits), dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    arr -= arr.max()
    exp = np.exp(arr)
    denom = exp.sum()
    if denom <= 0:
        return np.ones_like(exp) / exp.size
    return exp / denom


def _entropy_np(probs: np.ndarray) -> float:
    if probs.size == 0:
        return 0.0
    safe = np.clip(probs, 1e-12, None)
    return float(-np.sum(safe * np.log(safe)))

SUCCESS_THRESHOLD = 3.0

DUET_MAP_SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "DUET", "map_nav_src")
if DUET_MAP_SRC not in sys.path:
    sys.path.insert(0, DUET_MAP_SRC)

_DUET_UTILS_PATH = os.path.join(DUET_MAP_SRC, "utils")
_existing_utils = sys.modules.get("utils")
if _existing_utils and not hasattr(_existing_utils, "__path__"):
    wrapper = types.ModuleType("utils")
    for attr in dir(_existing_utils):
        if attr.startswith("__") and attr not in {"__file__", "__name__", "__doc__"}:
            setattr(wrapper, attr, getattr(_existing_utils, attr))
        elif not attr.startswith("__"):
            setattr(wrapper, attr, getattr(_existing_utils, attr))
    wrapper.__file__ = getattr(_existing_utils, "__file__", None)
    wrapper.__package__ = "utils"
    wrapper.__path__ = [_DUET_UTILS_PATH]
    sys.modules["utils_backup_vln"] = _existing_utils
    sys.modules["utils"] = wrapper

try:
    import MatterSim  # type: ignore

    if not hasattr(MatterSim.Simulator, "setBatchSize"):
        def _noop_set_batch_size(self, *args, **kwargs):  # pragma: no cover
            return None
        MatterSim.Simulator.setBatchSize = _noop_set_batch_size  # type: ignore[attr-defined]
    if not hasattr(MatterSim.Simulator, "initialize"):
        def _noop_initialize(self, *args, **kwargs):  # pragma: no cover
            return None
        MatterSim.Simulator.initialize = _noop_initialize  # type: ignore[attr-defined]
    _orig_new_episode = MatterSim.Simulator.newEpisode

    def _compat_new_episode(self, scanIds, viewpointIds, headings, elevations):  # pragma: no cover
        if isinstance(scanIds, (list, tuple)):
            scanIds = scanIds[0]
        if isinstance(viewpointIds, (list, tuple)):
            viewpointIds = viewpointIds[0]
        if isinstance(headings, (list, tuple)):
            headings = headings[0]
        if isinstance(elevations, (list, tuple)):
            elevations = elevations[0]
        return _orig_new_episode(self, scanIds, viewpointIds, headings, elevations)

    MatterSim.Simulator.newEpisode = _compat_new_episode  # type: ignore[attr-defined]

    _orig_make_action = MatterSim.Simulator.makeAction

    def _compat_make_action(self, index, heading, elevation):  # pragma: no cover
        if isinstance(index, (list, tuple)):
            index = index[0]
        if isinstance(heading, (list, tuple)):
            heading = heading[0]
        if isinstance(elevation, (list, tuple)):
            elevation = elevation[0]
        return _orig_make_action(self, index, heading, elevation)

    MatterSim.Simulator.makeAction = _compat_make_action  # type: ignore[attr-defined]
    _orig_get_state = MatterSim.Simulator.getState

    def _compat_get_state(self, *args, **kwargs):  # pragma: no cover
        state = _orig_get_state(self, *args, **kwargs)
        if isinstance(state, (list, tuple)):
            return state
        return [state]

    MatterSim.Simulator.getState = _compat_get_state  # type: ignore[attr-defined]
except Exception as exc:  # pragma: no cover
    print("[duet_adapter] Warning: MatterSim not available:", exc)


class DUETWrapper:
    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        *,
        root_dir: Optional[str] = None,
        split: str = "val_unseen",
        warm_cache: bool = False,
    ) -> None:
        self.ckpt_path = ckpt_path
        self.device = device
        self.split = split
        self.warm_cache = bool(warm_cache)
        self._base_cache: Dict[str, Dict[str, Any]] = {}
        self._override_cache: Dict[str, Dict[str, Any]] = {}
        self._override_plan: Dict[str, Dict[str, int]] = {}
        self._instr_index: Dict[str, Dict[str, Any]] = {}

        # Import DUET modules
        base = "external.DUET.map_nav_src.r2r"
        self.parser = importlib.import_module(f"{base}.parser")
        self.main_nav = importlib.import_module(f"{base}.main_nav")
        self.agent_mod = importlib.import_module(f"{base}.agent")

        # Build args and dataset
        args = self.parser.parse_args()
        if root_dir:
            args.root_dir = root_dir
            args = self.parser.postprocess_args(args)
        args.features = "vitbase"
        args.image_feat_size = 768
        args.resume_file = ckpt_path
        args.test = True
        args.detailed_output = True
        args.batch_size = 1
        args.feedback = 'argmax'
        print(f"[duet_adapter] img_ft_file={args.img_ft_file} exists={os.path.exists(args.img_ft_file)}")
        print(f"[duet_adapter] anno_dir={args.anno_dir}")
        print(f"[duet_adapter] image_feat_size={args.image_feat_size}")

        self.args = args
        _, val_envs, _ = self.main_nav.build_dataset(args, rank=0, is_test=True)
        if split not in val_envs:
            raise ValueError(f"DUET split not found: {split}")
        self.env = val_envs[split]
        try:
            self.env.reset_epoch(shuffle=False)
        except Exception:
            pass
        self._instr_index = {entry["instr_id"]: entry for entry in getattr(self.env, "data", [])}
        self.agent = self.agent_mod.GMapNavAgent(args, self.env, rank=0)
        print(f"[duet_adapter] agent image_feat_size={self.agent.args.image_feat_size}")
        if args.resume_file:
            try:
                self.agent.load(args.resume_file)
            except Exception as exc:  # pragma: no cover
                print("[DUET] warning: load checkpoint failed:", exc)

    def _flatten_path(self, trajectory: List[Any]) -> List[str]:
        nodes: List[str] = []
        for segment in trajectory:
            if isinstance(segment, list):
                for node in segment:
                    if node is not None:
                        nodes.append(str(node))
            elif segment is not None:
                nodes.append(str(segment))
        return nodes

    def _run_agent(self) -> List[Dict[str, Any]]:
        self.agent.test(use_dropout=False, feedback='argmax', iters=None)
        return self.agent.get_results(detailed_output=True)

    def _get_instr_entry(self, instr_id: str) -> Dict[str, Any]:
        if instr_id not in self._instr_index:
            raise KeyError(f"instr_id {instr_id} not found in DUET dataset")
        return copy.deepcopy(self._instr_index[instr_id])

    def _compute_ne_sr(self, scan: str, end_vp: str, goal_vp: str) -> Tuple[float, bool]:
        distances = getattr(self.env, "shortest_distances", {})
        dist = float("inf")
        if scan in distances:
            scan_table = distances[scan]
            if end_vp in scan_table and goal_vp in scan_table[end_vp]:
                dist = float(scan_table[end_vp][goal_vp])
        success = math.isfinite(dist) and dist <= SUCCESS_THRESHOLD
        return dist, success

    def _run_single(
        self,
        instr_id: str,
        max_steps: int,
        override: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        sample = self._get_instr_entry(instr_id)
        original_data = self.env.data
        original_batch_size = self.env.batch_size
        original_ix = getattr(self.env, "ix", 0)
        original_env_batch = getattr(self.env, "env", None)
        original_inner_batch = getattr(original_env_batch, "batch_size", None) if original_env_batch else None
        prev_max_len = getattr(self.agent.args, "max_action_len", max_steps)
        prev_override = getattr(self.agent, "external_override", None)
        try:
            self.env.data = [sample]
            self.env.batch_size = 1
            self.env.ix = 0
            if original_env_batch is not None and original_inner_batch is not None:
                original_env_batch.batch_size = 1
            try:
                self.env.reset_epoch(shuffle=False)
            except Exception:
                pass
            self.agent.env = self.env
            self.agent.feedback = 'argmax'
            self.agent.args.max_action_len = max_steps
            if override:
                payload = dict(override)
                payload.setdefault("instr_id", instr_id)
                self.agent.external_override = payload
            else:
                self.agent.external_override = None
            trajs = self.agent.rollout(train_ml=None, train_rl=False, reset=True)
        finally:
            self.env.data = original_data
            self.env.batch_size = original_batch_size
            self.env.ix = original_ix
            if original_env_batch is not None and original_inner_batch is not None:
                original_env_batch.batch_size = original_inner_batch
            self.agent.args.max_action_len = prev_max_len
            self.agent.external_override = prev_override
        selected = None
        for traj in trajs:
            if traj.get("instr_id") == instr_id:
                selected = traj
                break
        if selected is None:
            selected = trajs[0]
        node_path = self._flatten_path(selected.get("trajectory", selected.get("path", [])) or [])
        scan = sample.get("scan")
        goal_path = sample.get("path", [])
        goal_vp = goal_path[-1] if goal_path else node_path[-1] if node_path else ""
        end_vp = node_path[-1] if node_path else goal_vp
        ne, success = self._compute_ne_sr(scan, end_vp, goal_vp)
        selected.setdefault("details", {}).setdefault("_step_trace", [])
        selected["ne"] = ne
        selected["success"] = int(success)
        selected["trajectory"] = node_path
        return selected

    def _prediction_to_candidate(self, pred: Dict[str, Any]) -> Dict[str, Any]:
        details = pred.get("details", {}) or {}
        steps = list(details.get("_step_trace", []))
        node_path = self._flatten_path(pred.get("trajectory", []) or [])
        path_entries = [{"node_id": node, "step_length": 1.0} for node in node_path]
        return {
            "instr_id": pred.get("instr_id"),
            "steps": steps,
            "node_path": node_path,
            "path_entries": path_entries,
            "score": float(pred.get("score", 0.0)),
            "logprob": float(pred.get("score", 0.0)),
        }

    def _ensure_base_cache(self) -> None:
        if self._base_cache:
            return
        preds = self._run_agent()
        self._base_cache = {
            pred["instr_id"]: {"candidates": [self._prediction_to_candidate(pred)]}
            for pred in preds
        }

    def _decode_once(
        self,
        item: Dict[str, Any],
        max_steps: int,
        override: Optional[Dict[str, int]],
        tag: str,
    ) -> Dict[str, Any]:
        instr_id = item.get("instr_id")
        if instr_id is None:
            raise ValueError("Instruction item missing instr_id")
        traj = self._run_single(instr_id, max_steps, override=override)
        candidate = self._prediction_to_candidate(traj)
        ne = traj.get("ne", float("inf"))
        success = int(traj.get("success", 0))
        candidate.setdefault("aux", {})
        candidate["aux"] = dict(candidate["aux"])
        candidate["aux"]["source"] = tag
        candidate["instr_id"] = instr_id
        candidate["ne"] = ne
        candidate["success"] = success
        return {
            "candidate": candidate,
            "steps": list(candidate.get("steps", [])),
        }

    def _select_override_from_steps(self, steps: List[Dict[str, Any]]) -> Optional[Dict[str, int]]:
        best_idx = -1
        best_entropy = -np.inf
        best_probs: Optional[np.ndarray] = None
        for idx, step in enumerate(steps):
            logits = step.get("action_logits")
            if not logits:
                continue
            probs = _softmax_np(logits)
            ent = _entropy_np(probs)
            if ent > best_entropy:
                best_entropy = ent
                best_probs = probs
                best_idx = idx
        if best_idx < 0 or best_probs is None:
            return None
        order = np.argsort(-best_probs)
        if order.size <= 1:
            return None
        base_idx = int(order[0])
        alt_idx = -1
        for idx in order[1:]:
            if int(idx) != base_idx:
                alt_idx = int(idx)
                break
        if alt_idx < 0:
            return None
        return {"t": best_idx, "a": alt_idx}

    def _compute_override_plan(self) -> None:
        plan: Dict[str, Dict[str, int]] = {}
        for instr_id, entry in self._base_cache.items():
            candidates = entry.get("candidates") or []
            if not candidates:
                continue
            steps = candidates[0].get("steps", [])
            override = self._select_override_from_steps(steps)
            if override:
                plan[instr_id] = override
        self._override_plan = plan

    def _populate_override_cache(self) -> None:
        self._ensure_base_cache()
        if not self._override_plan:
            self._compute_override_plan()
        if not self._override_plan:
            self._override_cache = {}
            return
        self.agent.external_override_map = dict(self._override_plan)
        preds = self._run_agent()
        self.agent.external_override_map = {}
        override_ids = set(self._override_plan.keys())
        self._override_cache = {
            pred["instr_id"]: {"candidates": [self._prediction_to_candidate(pred)]}
            for pred in preds
            if pred["instr_id"] in override_ids
        }

    def get_override_plan(self, instr_ids: List[str]) -> Dict[str, Dict[str, int]]:
        self._ensure_base_cache()
        if not self._override_plan:
            self._compute_override_plan()
        return {instr_id: self._override_plan[instr_id] for instr_id in instr_ids if instr_id in self._override_plan}

    def get_predictions(self, instr_ids: List[str], use_override: bool = False) -> Dict[str, Dict[str, Any]]:
        if self.warm_cache:
            if use_override:
                self._populate_override_cache()
                cache = self._override_cache
            else:
                self._ensure_base_cache()
                cache = self._base_cache
            return {instr_id: cache.get(instr_id) for instr_id in instr_ids if cache.get(instr_id)}
        results: Dict[str, Dict[str, Any]] = {}
        for instr_id in instr_ids:
            try:
                item = self._get_instr_entry(instr_id)
            except KeyError:
                continue
            decoded = self._decode_once(item, self.args.max_action_len, None, tag="base")
            results[instr_id] = {"candidates": [decoded["candidate"]]}
        return results

    def decode(
        self,
        item: Dict[str, Any],
        beam_size: int = 1,
        max_steps: int = 35,
        override: Optional[Dict[str, int]] = None,
        tag: str = "base",
    ) -> Dict[str, Any]:
        if not self.warm_cache:
            return self._decode_once(item, max_steps, override, tag)
        instr_id = item.get("instr_id")
        if not instr_id:
            return {}
        if not override:
            self._ensure_base_cache()
            entry = self._base_cache.get(instr_id)
            return entry or {}
        self._populate_override_cache()
        return self._override_cache.get(instr_id, {})

    def predict(self, state: Any, apply_dropout: bool = False):  # noqa: D401
        """Recompute action logits for a given DUET step-state.

        For now, we do not support re-evaluating arbitrary panorama states from
        outside DUET's own env; the reranker will treat pano probe as a no-op
        if no state is available.
        """
        logits = state.get("action_logits", []) if isinstance(state, dict) else []
        meta = {"stop_idx": 0}
        return logits, meta


def build_duet(ckpt_path: str, device: str = "cuda", **kw) -> DUETWrapper:
    return DUETWrapper(
        ckpt_path=ckpt_path,
        device=device,
        root_dir=kw.get("root_dir"),
        split=kw.get("split", "val_unseen"),
        warm_cache=kw.get("warm_cache", False),
    )

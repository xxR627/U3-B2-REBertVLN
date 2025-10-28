"""Adapter bridging inference.py beam/greedy decoder with Recurrent VLN-BERT."""
from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Configure global args used across original codebase (vlnbert, env, utils)
# -----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
SIM_BUILD_DIR = os.path.join(ROOT, "Matterport3DSimulator", "build")
if SIM_BUILD_DIR not in sys.path:
    sys.path.append(SIM_BUILD_DIR)
ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
if SIM_BUILD_DIR not in ld_library_path.split(":"):
    os.environ["LD_LIBRARY_PATH"] = SIM_BUILD_DIR + (":" + ld_library_path if ld_library_path else "")
R2R_SRC_DIR = os.path.join(ROOT, "r2r_src")
if R2R_SRC_DIR not in sys.path:
    sys.path.append(R2R_SRC_DIR)

_SAVED_ARGV = sys.argv
sys.argv = ["inference_adapter"]
from r2r_src import param  # type: ignore
sys.argv = _SAVED_ARGV

args = param.args
args.vlnbert = "prevalent"
args.features = "places365"
args.angle_feat_size = 128
args.maxInput = 80
args.maxAction = 35
args.batchSize = 1
args.feature_size = 2048
args.ignoreid = -100
args.featdropout = 0.4
args.dropout = 0.5
args.gamma = 0.9
args.normalize_loss = "total"
args.test_only = 0
sys.modules.setdefault("param", param)

import importlib

utils_module = importlib.import_module("r2r_src.utils")
sys.modules.setdefault("utils", utils_module)

sys.modules.setdefault("model_OSCAR", importlib.import_module("r2r_src.model_OSCAR"))
sys.modules.setdefault("model_PREVALENT", importlib.import_module("r2r_src.model_PREVALENT"))
env_module = importlib.import_module("r2r_src.env")
sys.modules.setdefault("env", env_module)
agent_module = importlib.import_module("r2r_src.agent")
sys.modules.setdefault("agent", agent_module)
eval_module = importlib.import_module("r2r_src.eval")
sys.modules.setdefault("eval", eval_module)

from r2r_src.model_PREVALENT import VLNBERT as RecurrentVLNBERT  # type: ignore
from r2r_src.utils import angle_feature, length2mask, padding_idx, read_img_features
from r2r_src.vlnbert.vlnbert_init import get_tokenizer  # type: ignore

R2RBatch = env_module.R2RBatch  # type: ignore
Evaluation = eval_module.Evaluation  # type: ignore

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------------
# Helper dataclasses
# -----------------------------------------------------------------------------


def _clone_tensor(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t.clone()


@dataclass
class NavigatorState:
    """State container for a single navigation episode."""

    item: Dict[str, Any]
    instr_id: str
    scan: str
    viewpoint: str
    node_id: str
    view_index: int
    heading: float
    elevation: float
    instr_encoding: List[int]
    obs_feature: np.ndarray
    candidates: List[Dict[str, Any]]
    distance: float
    start_distance: float
    goal_viewpoint: str
    step: int = 0
    done: bool = False
    path: List[Tuple[str, float, float]] = field(default_factory=list)
    path_entries: List[Dict[str, float]] = field(default_factory=list)
    progress: float = 0.0
    prev_progress: float = 0.0
    language_features: Optional[torch.Tensor] = None
    language_attention_mask: Optional[torch.Tensor] = None
    token_type_ids: Optional[torch.Tensor] = None
    h_t: Optional[torch.Tensor] = None
    action_feat: Optional[np.ndarray] = None

    def clone(self) -> "NavigatorState":
        return NavigatorState(
            item=self.item,
            instr_id=self.instr_id,
            scan=self.scan,
            viewpoint=self.viewpoint,
            node_id=self.node_id,
            view_index=self.view_index,
            heading=self.heading,
            elevation=self.elevation,
            instr_encoding=list(self.instr_encoding),
            obs_feature=self.obs_feature.copy(),
            candidates=[copy.deepcopy(c) for c in self.candidates],
            distance=self.distance,
            start_distance=self.start_distance,
            goal_viewpoint=self.goal_viewpoint,
            step=self.step,
            done=self.done,
            path=list(self.path),
            path_entries=[dict(entry) for entry in self.path_entries],
            progress=self.progress,
            prev_progress=self.prev_progress,
            language_features=_clone_tensor(self.language_features),
            language_attention_mask=_clone_tensor(self.language_attention_mask),
            token_type_ids=_clone_tensor(self.token_type_ids),
            h_t=_clone_tensor(self.h_t),
            action_feat=None if self.action_feat is None else self.action_feat.copy(),
        )


# -----------------------------------------------------------------------------
# Model wrapper
# -----------------------------------------------------------------------------


class VLNModelWrapper:
    def __init__(self, checkpoint_path: str):
        self.model = RecurrentVLNBERT(feature_size=args.feature_size + args.angle_feat_size)
        self.model.to(DEVICE)
        self.model.eval()
        self._load_checkpoint(checkpoint_path)
        self._debug_prints = 0

    def _load_checkpoint(self, ckpt_path: str) -> None:
        state = torch.load(ckpt_path, map_location=DEVICE)
        if isinstance(state, dict) and "vln_bert" in state:
            current = self.model.state_dict()
            current.update(state["vln_bert"]["state_dict"])
            self.model.load_state_dict(current, strict=False)
        else:
            self.model.load_state_dict(state, strict=False)

    def _ensure_language(self, state: NavigatorState) -> None:
        if state.language_features is not None:
            return
        sentence = torch.tensor(state.instr_encoding, dtype=torch.long, device=DEVICE).unsqueeze(0)
        attention_mask = (sentence != padding_idx).long()
        token_type_ids = torch.zeros_like(attention_mask, device=DEVICE)
        language_inputs = {
            "mode": "language",
            "sentence": sentence,
            "attention_mask": attention_mask,
            "lang_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        with torch.no_grad():
            h_t, language_features = self.model(**language_inputs)
        state.language_features = language_features
        state.language_attention_mask = attention_mask
        state.token_type_ids = token_type_ids
        state.h_t = h_t

    def predict(self, state: NavigatorState, apply_dropout: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._ensure_language(state)
        prev_mode = self.model.training
        if apply_dropout:
            self.model.train()
        else:
            self.model.eval()

        candidates = state.candidates
        stop_idx = len(candidates)
        candidate_count = stop_idx + 1

        cand_feat = np.zeros((1, candidate_count, args.feature_size + args.angle_feat_size), dtype=np.float32)
        for i, cand in enumerate(candidates):
            cand_feat[0, i, :] = cand["feature"]
        input_a_t = state.action_feat if state.action_feat is not None else angle_feature(state.heading, state.elevation)

        candidate_feat = torch.from_numpy(cand_feat).to(DEVICE)
        input_a_t = torch.from_numpy(input_a_t).unsqueeze(0).to(DEVICE)
        candidate_leng = [candidate_count]

        language_features = state.language_features
        h_t = state.h_t
        if h_t is None or language_features is None:
            raise RuntimeError("Language features not prepared")

        if state.step >= 1 or args.vlnbert == "prevalent":
            language_features = torch.cat((h_t.unsqueeze(1), language_features[:, 1:, :]), dim=1)

        visual_temp_mask = (length2mask(candidate_leng) == 0).long().to(DEVICE)
        visual_attention_mask = torch.cat((state.language_attention_mask, visual_temp_mask), dim=-1)

        visual_inputs = {
            "mode": "visual",
            "sentence": language_features,
            "attention_mask": visual_attention_mask,
            "lang_mask": state.language_attention_mask,
            "vis_mask": visual_temp_mask,
            "token_type_ids": state.token_type_ids,
            "action_feats": input_a_t,
            "cand_feats": candidate_feat,
        }

        with torch.no_grad():
            h_t_new, logit = self.model(**visual_inputs)

        candidate_mask = length2mask(candidate_leng)
        logit = logit.masked_fill_(torch.tensor(candidate_mask, device=DEVICE), float("-inf"))
        logit = logit.squeeze(0)

        stop_logit = logit[stop_idx]
        motion_logits = logit[:stop_idx]
        merged = torch.cat((stop_logit.unsqueeze(0), motion_logits), dim=0)
        logits_np = merged.detach().cpu().numpy()

        if os.getenv("VLN_DEBUG") and self._debug_prints < 6:
            probs = F.softmax(torch.from_numpy(logits_np), dim=0).numpy()
            print(
                f"[debug] step={state.step} candidates={len(candidates)} stop_idx={stop_idx}"
                f" logits={logits_np[:min(5, len(logits_np))]} probs={probs[:min(5, len(probs))]}"
            )
            self._debug_prints += 1

        state.language_features = language_features.detach()
        state.h_t = h_t_new.detach()
        state.action_feat = input_a_t.squeeze(0).detach().cpu().numpy()

        meta = {
            "stop_idx": 0,
            "progress": state.progress,
            "dist": state.distance,
            "shortest_est": state.start_distance,
        }

        self.model.train(prev_mode)
        return logits_np, meta


# -----------------------------------------------------------------------------
# Environment wrapper
# -----------------------------------------------------------------------------


class SingleTrajectoryEnv:
    def __init__(self, r2r_env: R2RBatch, evaluator: Evaluation, feature_store: Dict[str, np.ndarray], split: str):
        self.r2r_env = r2r_env
        self.evaluator = evaluator
        self.feature_store = feature_store
        self.angle_features = r2r_env.angle_feature
        self.distances = r2r_env.distances
        self.split = split
        self.size = len(r2r_env.data)
        self.position = 0
        self.metrics: List[Dict[str, float]] = []
        self.predictions: List[Dict[str, Any]] = []
        self._init_distance_cache()

    def _init_distance_cache(self) -> None:
        self._shortest_cache: Dict[str, float] = {}
        for item in self.r2r_env.data:
            key = item["instr_id"]
            start = item["path"][0]
            goal = item["path"][-1]
            self._shortest_cache[key] = self.distances[item["scan"]][start][goal]

    # ------------------------------------------------------------------
    # Iterator helpers
    # ------------------------------------------------------------------
    def reset_epoch(self) -> None:
        self.r2r_env.reset_epoch(shuffle=False)
        self.position = 0

    def reset(self) -> NavigatorState:
        if self.position == 0:
            self.reset_epoch()
        if self.position >= self.size:
            raise StopIteration
        obs = self.r2r_env.reset()[0]
        item = self.r2r_env.batch[0]
        self.position += 1
        state = self._build_state_from_obs(obs, item, step=0, path=[(obs["viewpoint"], obs["heading"], obs["elevation"])], step_length=0.0)
        return state

    def clone_state(self, state: NavigatorState) -> NavigatorState:
        return state.clone()

    def _build_state_from_obs(
        self,
        obs: Dict[str, Any],
        item: Dict[str, Any],
        step: int,
        path: List[Tuple[str, float, float]],
        step_length: float,
        prev_state: Optional[NavigatorState] = None,
    ) -> NavigatorState:
        scan = obs["scan"]
        viewpoint = obs["viewpoint"]
        view_index = obs.get("viewIndex", 0)
        heading = obs["heading"]
        elevation = obs["elevation"]
        long_id = f"{scan}_{viewpoint}"
        feature = self.feature_store[long_id]
        feature_concat = np.concatenate((feature, self.angle_features[view_index]), -1)
        candidates = self.r2r_env.make_candidate(feature, scan, viewpoint, view_index)
        goal = item["path"][-1]
        distance = self.distances[scan][viewpoint][goal]
        start_distance = prev_state.start_distance if prev_state else max(distance, 1e-6)
        progress = 1.0 if start_distance < 1e-6 else max(0.0, min(1.0, 1.0 - distance / start_distance))
        prev_progress = prev_state.progress if prev_state else 0.0
        entry = {"node_id": viewpoint, "step_length": float(step_length)}
        path_entries = list(prev_state.path_entries) if prev_state else []
        path_entries.append(entry)
        action_feat = angle_feature(heading, elevation)
        state = NavigatorState(
            item=item,
            instr_id=item["instr_id"],
            scan=scan,
            viewpoint=viewpoint,
            node_id=viewpoint,
            view_index=view_index,
            heading=heading,
            elevation=elevation,
            instr_encoding=list(obs["instr_encoding"]),
            obs_feature=feature_concat,
            candidates=candidates,
            distance=distance,
            start_distance=start_distance,
            goal_viewpoint=goal,
            step=step,
            done=False,
            path=list(path),
            path_entries=path_entries,
            progress=progress,
            prev_progress=prev_progress,
            action_feat=action_feat,
        )
        if prev_state is not None:
            state.language_features = _clone_tensor(prev_state.language_features)
            state.language_attention_mask = _clone_tensor(prev_state.language_attention_mask)
            state.token_type_ids = _clone_tensor(prev_state.token_type_ids)
            state.h_t = _clone_tensor(prev_state.h_t)
        return state

    def step(self, state: NavigatorState, action: int) -> Tuple[NavigatorState, Dict[str, Any]]:
        base = state.clone()
        if action == 0:
            base.done = True
            meta = {
                "dist": base.distance,
                "progress": base.progress,
                "progress_delta": 0.0,
                "shortest_est": base.start_distance,
                "step_length": 0.0,
            }
            return base, meta
        idx = action - 1
        if idx >= len(base.candidates):
            raise IndexError("Invalid action index")
        cand = base.candidates[idx]
        step_length = float(self.distances[base.scan][base.viewpoint][cand["viewpointId"]])
        if os.getenv("VLN_DEBUG") and base.step < 3:
            cand_dist = cand.get("distance")
            cand_dist_str = f"{cand_dist:.3f}" if isinstance(cand_dist, (int, float)) else "None"
            print(
                f"[debug-step] step={base.step} action={action} cur={base.viewpoint} -> {cand['viewpointId']}"
                f" length={step_length:.3f} cand_distance={cand_dist_str}"
            )
        next_path = list(base.path)
        next_path.append((cand["viewpointId"], cand["heading"], cand["elevation"]))
        item = base.item
        obs_dict = {
            "scan": item["scan"],
            "viewpoint": cand["viewpointId"],
            "viewIndex": cand["pointId"],
            "heading": cand["heading"],
            "elevation": cand["elevation"],
            "instr_encoding": base.instr_encoding,
        }
        next_state = self._build_state_from_obs(
            obs_dict,
            item,
            step=base.step + 1,
            path=next_path,
            step_length=step_length,
            prev_state=base,
        )
        progress_delta = next_state.progress - base.progress
        meta = {
            "dist": next_state.distance,
            "progress": next_state.progress,
            "progress_delta": progress_delta,
            "shortest_est": next_state.start_distance,
            "step_length": step_length,
        }
        return next_state, meta

    def evaluate_path(
        self,
        state: NavigatorState,
        trajectory: Optional[List[Tuple[str, float, float]]] = None,
        record: bool = True,
    ) -> Dict[str, float]:
        """Score a trajectory and optionally log it.

        Args:
            state: final navigation state (used for stop distance / InstrID).
            trajectory: optional path [(vp, heading, elevation) ...]; if None uses state's path.
            record: when False, metrics/predictions won't be stored.
        """

        if state is None:
            return {}

        if trajectory is None:
            if state.path:
                trajectory = state.path
            else:
                trajectory = [(state.viewpoint, state.heading, state.elevation)]

        instr_id = state.instr_id
        stop_distance = state.distance
        from collections import defaultdict
        self.evaluator.scores = defaultdict(list)
        self.evaluator._score_item(instr_id, trajectory)
        scores = self.evaluator.scores
        nav_error = float(np.average(scores["nav_errors"]))
        oracle_error = float(np.average(scores["oracle_errors"]))
        steps = float(np.average(scores["trajectory_steps"]))
        lengths = float(np.average(scores["trajectory_lengths"]))
        shortest = float(np.average(scores["shortest_lengths"]))
        sr = float(len([e for e in scores["nav_errors"] if e < self.evaluator.error_margin]) / len(scores["nav_errors"]))
        osr = float(len([e for e in scores["oracle_errors"] if e < self.evaluator.error_margin]) / len(scores["oracle_errors"]))
        spl_list = [float(error < self.evaluator.error_margin) * l / max(l, p, 0.01)
                    for error, p, l in zip(scores["nav_errors"], scores["trajectory_lengths"], scores["shortest_lengths"])]
        spl = float(np.average(spl_list))
        summary = {
            "instr_id": instr_id,
            "nav_error": nav_error,
            "oracle_error": oracle_error,
            "steps": steps,
            "lengths": lengths,
            "shortest": shortest,
            "sr": sr,
            "spl": spl,
            "osr": osr,
            "stop_distance": stop_distance,
        }
        if record:
            self.metrics.append(summary)
            self.predictions.append({"instr_id": instr_id, "trajectory": trajectory})
        return summary

    def path_length(self, entries: Sequence[Dict[str, float]]) -> float:
        return float(sum(entry.get("step_length", 0.0) for entry in entries))

    def summarize(self) -> Dict[str, float]:
        if not self.metrics:
            return {}
        keys = ["nav_error", "oracle_error", "steps", "lengths", "shortest", "sr", "spl", "osr", "stop_distance"]
        summary = {key: float(np.mean([m[key] for m in self.metrics])) for key in keys}
        summary["count"] = len(self.metrics)
        return summary

    def config_hash(self, extra: Sequence[str]) -> str:
        payload = "|".join([self.split] + list(extra))
        return hashlib.md5(payload.encode("utf-8")).hexdigest()[:8]


# -----------------------------------------------------------------------------
# Builder
# -----------------------------------------------------------------------------


def build_model_and_env(inference_args) -> Tuple[VLNModelWrapper, SingleTrajectoryEnv]:
    seed = inference_args.seed if inference_args.seed is not None else 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    tokenizer = get_tokenizer(args)

    feature_path = os.path.join("img_features", "ResNet-152-places365.tsv")
    feat_dict = read_img_features(feature_path, test_only=False)

    r2r_env = R2RBatch(feat_dict, batch_size=1, splits=[inference_args.split], tokenizer=tokenizer)
    evaluator = Evaluation([inference_args.split], None, tokenizer)

    checkpoint_path = os.path.join("snap", "VLNBERT-PREVALENT-final", "state_dict", "best_val_unseen")
    model = VLNModelWrapper(checkpoint_path)

    env = SingleTrajectoryEnv(r2r_env, evaluator, feat_dict, inference_args.split)
    return model, env


def iter_episodes(env: SingleTrajectoryEnv) -> Iterable[int]:
    env.reset_epoch()
    for idx in range(env.size):
        yield idx

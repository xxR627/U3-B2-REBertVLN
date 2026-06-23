from types import SimpleNamespace

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import Hypothesis, _apply_age_trigger, rerank_with_pano


class StubClipBackend:
    def __init__(self, value=0.5):
        self.value = value
        self.stats = SimpleNamespace(score_calls=0, cache_hit_img=0, cache_hit_txt=0)

    def backend_name(self):
        return "stub"

    def available(self):
        return True

    def clear_caches(self):
        pass

    def score(self, text, pano_views, *, pool, topk, cache_key=None):
        self.stats.score_calls += 1
        return self.value


def _candidate(entropies, top1):
    step_records = []
    for idx, ent in enumerate(entropies):
        state = SimpleNamespace(scan="scan", viewpoint=f"vp{idx}", heading=0.0, elevation=0.0)
        step_records.append(
            {
                "state": state,
                "entropy": ent,
                "progress": 0.0,
                "dist_success": 4.5,
                "p_top1_base": top1[idx],
                "step_index": idx,
                "candidate_ids": ["a", "b"],
            }
        )
    return Hypothesis(
        node_path=[0],
        action_path=[],
        sum_logprob=0.0,
        length=len(step_records),
        score=0.0,
        state=None,
        path_len=0.0,
        path_entries=[],
        aux={},
        finished=True,
        entropies=list(entropies),
        visited=set(),
        step_records=step_records,
    )


def test_age_gating_skips_clip_when_deltas_small():
    cand = _candidate([0.2, 0.2, 0.2], [0.4, 0.4, 0.4])
    backend = StubClipBackend()
    age_cfg = {
        "enabled": True,
        "entropy_src": "action",
        "norm": "minmax",
        "w_int": 1.0,
        "w_ext": 1.0,
        "eps": 0.0,
        "tau_h": 0.5,
        "tau_p": 0.5,
        "clip_backend": backend,
        "clip_pool": "max",
        "clip_topk": 1,
        "clip_views": 1,
    }
    _apply_age_trigger([cand], {"adapter": None}, age_cfg)
    assert backend.stats.score_calls == 0
    assert cand.aux["age_used"] in (0, 1)


def test_age_selects_highest_risk_step_and_runs_clip():
    cand = _candidate([0.1, 0.9, 0.2], [0.3, 0.1, 0.4])
    backend = StubClipBackend(value=0.25)
    age_cfg = {
        "enabled": True,
        "entropy_src": "action",
        "norm": "minmax",
        "w_int": 1.0,
        "w_ext": 1.0,
        "eps": 0.0,
        "tau_h": 0.05,
        "tau_p": 0.05,
        "clip_backend": backend,
        "clip_pool": "max",
        "clip_topk": 1,
        "clip_views": 1,
    }
    _apply_age_trigger([cand], {"adapter": None}, age_cfg)
    assert backend.stats.score_calls >= 1
    assert cand.aux["age_used"] == 1
    assert cand.aux["age_tstar"] == 1
    assert cand.aux["_age_need_probe"] == 1


def test_reranker_probes_the_age_selected_step(monkeypatch):
    cand = _candidate([0.1, 0.9, 0.2], [0.3, 0.1, 0.4])
    seen_steps = []

    def fake_probe(_model, _env, record, _cfg):
        seen_steps.append(record["step_index"])
        return {
            "H_before": record["entropy"],
            "entropy": 0.2,
            "delta_progress": 0.0,
            "p_top1": 0.5,
            "stop_prob": 0.0,
            "pano_nan": 0,
            "sum_fused": 1.0,
            "pano_valid_ids": [],
            "base_ids": [],
            "id_intersection_ratio": 1.0,
            "per_view_num_cands": [],
            "p_top1_base": 0.4,
            "p_top1_pano": 0.5,
            "num_actions": 2,
        }

    monkeypatch.setattr("inference._pano_probe_at_step", fake_probe)
    rerank_with_pano(
        None,
        None,
        [cand],
        {
            "age": {
                "enabled": True,
                "entropy_src": "action",
                "norm": "minmax",
                "w_int": 1.0,
                "w_ext": 1.0,
                "tau_h": 0.05,
                "tau_p": 0.05,
                "clip_backend": StubClipBackend(),
            },
            "llm": {"adapter": None},
            "w1": 1.0,
            "w2": 0.0,
            "w3": 0.0,
            "pano_azim": 1,
            "pano_fuse": "logits",
        },
    )
    assert seen_steps == [1]

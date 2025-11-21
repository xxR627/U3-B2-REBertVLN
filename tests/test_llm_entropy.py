import math
from types import SimpleNamespace

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import Hypothesis, _apply_age_trigger


class StubAdapter:
    def __init__(self, entropies, top1):
        self._entropies = list(entropies)
        self._top1 = list(top1)

    def plan(self, prompt, *, topk=5, temperature=1.0):
        ent = self._entropies.pop(0)
        prob = self._top1.pop(0)
        return {
            "entropy": ent,
            "top1_prob": prob,
            "text": "turn left",
            "backend": "stub",
        }


def _make_candidate(entropies, top1):
    step_records = []
    for step, ent in enumerate(entropies):
        state = SimpleNamespace(scan="S1", viewpoint=f"V{step}", heading=0.1, elevation=0.0)
        step_records.append(
            {
                "state": state,
                "entropy": ent,
                "progress": 0.1 * step,
                "dist_success": 4.0,
                "p_top1_base": top1[step],
                "step_index": step,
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


def test_llm_plan_entropy_overrides_action_entropy():
    entropies = [0.2, 0.6, 0.9]
    top1 = [0.4, 0.35, 0.3]
    cand = _make_candidate(entropies, top1)
    stub = StubAdapter(entropies=[0.1, 0.7, 0.4], top1=[0.8, 0.5, 0.2])
    age_cfg = {
        "enabled": True,
        "entropy_src": "plan",
        "norm": "minmax",
        "w_int": 1.0,
        "w_ext": 0.0,
        "eps": 0.0,
        "tau_h": 0.0,
        "tau_p": 0.0,
        "clip_backend": None,
        "clip_pool": "max",
        "clip_topk": 1,
        "clip_views": 1,
    }
    llm_cfg = {"adapter": stub, "topk": 5, "temperature": 1.0}
    _apply_age_trigger([cand], llm_cfg, age_cfg)
    raw_vals = [rec["llm_entropy_raw"] for rec in cand.step_records]
    assert raw_vals == [0.1, 0.7, 0.4]
    norm_vals = [rec["llm_entropy_norm"] for rec in cand.step_records]
    assert all(0.0 <= v <= 1.0 for v in norm_vals)
    assert cand.aux["age_used"] == 1
    assert cand.aux["llm_entropy_src"] == "plan"


def test_llm_fallback_to_action_entropy_when_adapter_missing():
    cand = _make_candidate([0.3, 0.3], [0.5, 0.5])
    age_cfg = {
        "enabled": True,
        "entropy_src": "plan",
        "norm": "none",
        "w_int": 1.0,
        "w_ext": 0.0,
        "eps": 0.0,
        "tau_h": 0.0,
        "tau_p": 0.0,
        "clip_backend": None,
        "clip_pool": "max",
        "clip_topk": 1,
        "clip_views": 1,
    }
    _apply_age_trigger([cand], {"adapter": None}, age_cfg)
    assert cand.aux["llm_entropy_src"] == "action"
    assert math.isclose(cand.step_records[0]["llm_entropy_raw"], 0.3, rel_tol=1e-5)
    assert cand.aux["age_used"] in (0, 1)

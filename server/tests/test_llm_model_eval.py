"""scripts/llm_model_eval.py: the offline pieces (no API calls)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import llm_model_eval as ev  # noqa: E402


def test_sign_test_matches_known_values():
    r = ev.sign_test(8, 2)
    assert r["n_decided"] == 10 and r["share"] == 0.8
    assert r["p"] == pytest.approx(0.1094, abs=1e-4)
    # Clopper-Pearson 95% for 8/10.
    assert r["ci95"][0] == pytest.approx(0.444, abs=2e-3)
    assert r["ci95"][1] == pytest.approx(0.975, abs=2e-3)
    assert ev.sign_test(0, 0)["p"] == 1.0
    assert ev.sign_test(5, 0)["ci95"][1] == 1.0 and ev.sign_test(0, 5)["ci95"][0] == 0.0


def test_validate_uses_each_paths_own_rules():
    ok, parsed = ev.validate({"path": "live_nudge", "meta": {}}, '```json\n{"nudge": " ease up ", "importance": 70}\n```')
    assert ok and parsed["nudge"] == "ease up"
    ok, _ = ev.validate({"path": "live_suggestion", "meta": {}}, '{"suggestions": ["a", "b"], "importance": 4')
    assert not ok  # cut off mid-object
    item = {"path": "counterfactual", "meta": {"expected": 3}}
    good = '{"rewritten_text": "x", "rationale": "y", "simulated_heat": [10, 20, 30]}'
    short = '{"rewritten_text": "x", "rationale": "y", "simulated_heat": [10, 20]}'
    assert ev.validate(item, good)[0] and not ev.validate(item, short)[0]


def test_blind_presentation_hides_everything_but_parsed_fields():
    shown = ev._present("live_suggestion", True, {"suggestions": ["a"], "importance": 5, "importance_ok": True})
    assert shown == {"suggestions": ["a"], "importance": 5}
    assert ev._present("respond", False, {"raw": "```json ..."}) == {"UNUSABLE": True}


def test_auc_and_wilson():
    assert ev.auc([True, True, False, False], [0.9, 0.4, 0.4, 0.1]) == pytest.approx(0.875)
    lo, hi = ev.wilson(9, 10)
    assert 0.55 < lo < 0.62 and 0.97 < hi <= 1.0


class _RecordingLLM:
    last_usage = None
    last_stop_reason = None

    def __init__(self):
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return "ok"


def test_run_one_opts_listed_paths_into_per_call_thinking(monkeypatch):
    llm = _RecordingLLM()
    monkeypatch.setattr(ev, "_client", lambda model: llm)
    item = {"path": "counterfactual", "id": "x", "system": "s", "user": "u", "temperature": 0.7,
            "max_tokens": 100, "stream": False}
    ev.run_one(item, "claude-haiku-5-5")
    assert "thinking" not in llm.calls[-1]
    ev.run_one(item, "claude-haiku-5-5", thinking_paths={"counterfactual"})
    assert llm.calls[-1]["thinking"] == "adaptive"
    ev.run_one({**item, "path": "insights"}, "claude-haiku-5-5", thinking_paths={"counterfactual"})
    assert "thinking" not in llm.calls[-1]

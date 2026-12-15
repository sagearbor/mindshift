"""Quiet coach prompt v4 (server/coach_prompt_v4.py, MINDSHIFT_COACH_PROMPT_V4).

Pins: the flag is OFF by default and then nothing changes; flag on = one
prompt for every identity with a one-line-or-silence contract; the silent
path sends no event; the post-filter; v4 wins over v3 when both are on.
"""

from __future__ import annotations

import json

import pytest

import audio_pipeline as ap
import coach_prompt_v3 as v3
import coach_prompt_v4 as v4
from main import app, empathy_system_prompt, self_feedback_prompt
from test_audio_pipeline import (  # noqa: F401 - local_first_env is a fixture
    LOCAL_SID,
    StoppableTranscriber,
    _inject,
    _turn_local,
    local_first_env,
    open_ws,
)
from test_coach_gate_pipeline import _finals

OTHER_HEATED = "You never listen, this is all your fault."
QUESTION = "What do you think we should do about the car?"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(v4.FLAG, raising=False)
    monkeypatch.delenv(v3.FLAG, raising=False)


def test_flag_is_off_by_default_and_read_at_call_time(monkeypatch):
    assert not v4.enabled()
    monkeypatch.setenv(v4.FLAG, "1")
    assert v4.enabled()
    monkeypatch.setenv(v4.FLAG, "0")
    assert not v4.enabled()


@pytest.mark.parametrize("identity", v4.IDENTITIES)
def test_system_prompt_is_one_line_or_silence(identity):
    p = v4.system_prompt(identity, 50)
    assert '"line"' in p and '"suggestions"' not in p and '"nudge"' not in p
    assert "stay silent" in p.lower()
    assert v4._WHO[identity] in p
    for other in v4.IDENTITIES:
        if other != identity:
            assert v4._WHO[other] not in p
    # the worked examples include silent answers
    assert p.count('{"line": "", "importance": 0}') >= 2


def test_system_prompt_is_shorter_than_the_shipped_one():
    assert len(v4.system_prompt("other", 50)) < len(empathy_system_prompt(50, live=True)) * 2.5
    # and carries the wearer's typed background + relationship hint like production
    p = v4.system_prompt("other", 50, relationship="partner", session_context="asking for a raise")
    assert "<wearer_context>\nasking for a raise\n</wearer_context>" in p
    assert "likely the wearer's partner" in p
    assert "<wearer_library>" in v4.system_prompt("other", 50, library=True)


def test_low_empathy_dial_never_softens():
    p = v4.system_prompt("self", 10)
    assert "never tell them to soften" in p
    assert "never tell them to soften" not in v4.system_prompt("self", 70)


def test_trigger_note():
    assert v4.trigger_note((), {}) == ""
    note = v4.trigger_note(("heat", "floor"), {"heat": "never, fault", "floor": "52s"})
    assert "heated words on this turn (never, fault)" in note
    assert "held the floor a long time (52s)" in note
    assert "Detectors misfire" in note


@pytest.mark.parametrize("data,expected", [
    ({"line": "name the deadline", "importance": 85}, ("name the deadline", 85)),
    ({"line": "  ", "importance": 90}, ("", 0)),
    ({"line": "", "importance": 0}, ("", 0)),
    ({"line": "ask about the budget"}, ("ask about the budget", 100)),      # fail open
    ({"line": "x y", "importance": 250}, ("x y", 100)),
    ({"suggestions": ["a"], "importance": 90}, ("", 0)),                    # off contract
    ("nope", ("", 0)),
])
def test_parse(data, expected):
    assert v4.parse(data) == expected


@pytest.mark.parametrize("line,reason", [
    ("Let Speaker C finish", "label"),
    ("tell the wearer to stop", "label"),
    ("Pete", "unseen_name"),
    ("Good point, keep going", "praise"),
    ("one two three four five six seven eight nine ten eleven twelve thirteen", "too_long"),
    ("", "empty"),
])
def test_post_filter_drops(line, reason):
    assert v4.post_filter(line, "we talked about the car") == ("", reason)


def test_post_filter_keeps_a_grounded_line():
    line = "Skip 'always'; ask what they said in the car"
    assert v4.post_filter(line, "we talked about it in the car, like always") == (line, None)


def test_render_history_can_omit_the_per_kind_guidance():
    hist = {"turns": [], "coach": [], "self": False, "unknown": False}
    assert ap._OTHER_GUIDANCE in ap._render_history(hist)
    assert ap._OTHER_GUIDANCE not in ap._render_history(hist, guidance=False)


# ---------------------------------------------------------------------------
# Pipeline wiring (real WS path, scripted LLM double)
# ---------------------------------------------------------------------------


class ScriptedLLM:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, **_) -> str:
        self.calls.append((system, user))
        ans = self.answers.pop(0) if self.answers else {"line": "", "importance": 0}
        return json.dumps(ans)


@pytest.fixture
def quiet(monkeypatch, local_first_env):  # noqa: F811
    monkeypatch.setenv("MINDSHIFT_TRIGGER_GATE", "1")
    monkeypatch.setenv("MINDSHIFT_SPEAK_GATE", "0")
    yield


def _run(turns, llm, n_finals):
    client = _inject(StoppableTranscriber())
    app.state.llm_client = llm
    with open_ws(client, f"/ws/session/{LOCAL_SID}") as ws:
        for t in turns:
            ws.send_text(json.dumps(t))
        return _finals(ws, n_finals)


def test_flag_off_keeps_the_shipped_prompts(quiet):
    llm = ScriptedLLM([{"suggestions": ["a b", "c d", "e f"], "importance": 90}])
    [ev] = _run([_turn_local(text=OTHER_HEATED, start_time=0.0, end_time=3.0, is_self=False)], llm, 1)
    system, user = llm.calls[0]
    assert system == empathy_system_prompt(50, live=True)
    assert "automatic detector" not in user
    assert ev["suggestions"] == ["a b", "c d", "e f"]


def test_flag_on_other_turn_one_line(quiet, monkeypatch):
    monkeypatch.setenv(v4.FLAG, "1")
    llm = ScriptedLLM([{"line": "ask what they need about the fault", "importance": 90}])
    [ev] = _run([_turn_local(text=OTHER_HEATED, start_time=0.0, end_time=3.0, is_self=False)], llm, 1)
    system, user = llm.calls[0]
    assert system == v4.system_prompt("other", 50)
    assert "An automatic detector flagged this turn: heated words" in user
    assert ap._OTHER_GUIDANCE not in user          # the 3-cue guidance is not sent
    assert ev["suggestions"] == ["ask what they need about the fault"]
    assert ev["importance"] == 90


def test_flag_on_self_turn_uses_v4_and_keeps_nudge_kind(quiet, monkeypatch):
    monkeypatch.setenv(v4.FLAG, "1")
    llm = ScriptedLLM([{"line": "take back the fault line", "importance": 88}])
    [ev] = _run([_turn_local(text=OTHER_HEATED, start_time=0.0, end_time=3.0, is_self=True)], llm, 1)
    system, _user = llm.calls[0]
    assert system == v4.system_prompt("self", 50)
    assert system != self_feedback_prompt(50)
    assert ev["suggestions"] == ["take back the fault line"] and ev["kind"] == "nudge"


def test_silent_answer_sends_no_event(quiet, monkeypatch):
    monkeypatch.setenv(v4.FLAG, "1")
    llm = ScriptedLLM([
        {"line": "", "importance": 0},
        {"line": "answer the car question first", "importance": 88},
    ])
    [ev] = _run([
        _turn_local(text=OTHER_HEATED, start_time=0.0, end_time=3.0, is_self=False),
        _turn_local(text=QUESTION, start_time=4.0, end_time=6.0, is_self=False),
    ], llm, 1)
    assert len(llm.calls) == 2
    assert ev["utterance_text"] == QUESTION


def test_post_filter_silences_an_invented_name(quiet, monkeypatch):
    monkeypatch.setenv(v4.FLAG, "1")
    llm = ScriptedLLM([
        {"line": "Pete", "importance": 95},
        {"line": "answer the car question first", "importance": 88},
    ])
    [ev] = _run([
        _turn_local(text=OTHER_HEATED, start_time=0.0, end_time=3.0, is_self=False),
        _turn_local(text=QUESTION, start_time=4.0, end_time=6.0, is_self=False),
    ], llm, 1)
    assert ev["utterance_text"] == QUESTION


def test_v4_wins_over_v3(quiet, monkeypatch):
    monkeypatch.setenv(v4.FLAG, "1")
    monkeypatch.setenv(v3.FLAG, "1")
    llm = ScriptedLLM([{"line": "ask what they need about the fault", "importance": 90}])
    _run([_turn_local(text=OTHER_HEATED, start_time=0.0, end_time=3.0, is_self=False)], llm, 1)
    assert llm.calls[0][0] == v4.system_prompt("other", 50)

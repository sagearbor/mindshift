"""Transcript emotion labels (server/text_emotion.py) — dark by default.

The prompt and the neutral rule are the ones scored on MELD in
eval/emotion_text (2026-12-15); these tests pin the plumbing around them.
"""
import json
from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

import main
import text_emotion as te
from main import app, init_db
from test_dynamics import FIXTURE_LLM_JSON, FIXTURE_TURNS


def _reply(numbers, **weights):
    base = {"anger": 0, "disgust": 0, "fear": 0, "happiness": 0, "neutral": 100, "sadness": 0}
    base.update(weights)
    return json.dumps([{"i": n, **base} for n in numbers])


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("MINDSHIFT_TEXT_EMOTION", raising=False)
    assert te.enabled() is False
    monkeypatch.setenv("MINDSHIFT_TEXT_EMOTION", "1")
    assert te.enabled() is True
    monkeypatch.setenv("MINDSHIFT_TEXT_EMOTION", "off")
    assert te.enabled() is False


def test_short_conversation_is_one_window_long_one_is_chunked_with_context():
    assert te.plan_windows(16) == [(0, 0, 16)]
    assert te.plan_windows(30) == [(0, 0, 12), (6, 12, 24), (18, 24, 30)]
    assert te.plan_windows(0) == []


def test_window_user_numbers_turns_and_separates_context():
    text = te.window_user([(1, "A", "hi")], [(2, "B", "hello"), (3, "A", "bye")])
    assert text == "Earlier turns (context only):\n1. A: hi\n\nTurns to label:\n2. B: hello\n3. A: bye"


def test_decide_prefers_a_clear_feeling_over_a_slim_neutral_lead():
    probs = [0.35, 0, 0, 0, 0.50, 0.15]            # anger 35, neutral 50
    assert te.decide(probs) == ("anger", 0.35)      # 35 >= 0.6 * 50
    assert te.decide(probs, neutral_ratio=1.0) == ("neutral", 0.50)
    assert te.decide([0.2, 0, 0, 0, 0.8, 0]) == ("neutral", 0.8)
    assert te.decide([0, 0, 0, 0, 1.0, 0]) == ("neutral", 1.0)


def test_parse_window_keeps_good_rows_and_drops_garbage():
    raw = 'Sure: [{"i":1,"anger":90,"neutral":10},{"i":"x","anger":1},{"i":3,"anger":0,"neutral":0}, 7]'
    got = te.parse_window(raw)
    assert set(got) == {1}
    assert got[1][te.LABELS.index("anger")] == pytest.approx(0.9)
    assert te.parse_window("no json here") == {}


def test_label_turns_labels_every_turn_and_never_invents_one():
    turns = [("A", f"line {k}") for k in range(30)]
    calls = []

    def complete(system, user, temperature, max_tokens):
        calls.append(user)
        first = int(user.split("Turns to label:\n")[1].split(".")[0])
        if first == 13:                       # the middle window fails
            raise RuntimeError("boom")
        if first == 25:                       # the last window skips turn 30
            return _reply(range(25, 30), happiness=80, neutral=20)
        return _reply(range(1, 13), anger=40, neutral=60)

    out = te.label_turns(turns, complete)
    assert len(out) == 30 and len(calls) == 3
    assert out[0]["label"] == "anger" and out[0]["confidence"] == pytest.approx(0.4)
    assert out[0]["probs"]["neutral"] == pytest.approx(0.6)
    assert out[12:24] == [None] * 12           # failed call -> honest gaps, not "neutral"
    assert out[24]["label"] == "happiness"
    assert out[29] is None                     # the model left it out


@pytest.fixture
async def client():
    await init_db()
    main._rate_limiter.reset()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def _llm():
    m = MagicMock()

    def complete(system, user, **kwargs):
        if system == te.SYSTEM_PROMPT:
            return _reply(range(1, 13), sadness=70, neutral=30)
        return FIXTURE_LLM_JSON
    m.complete.side_effect = complete
    return m


@pytest.mark.anyio
async def test_analyze_has_no_emotion_and_makes_no_extra_call_when_flag_off(client, monkeypatch):
    monkeypatch.delenv("MINDSHIFT_TEXT_EMOTION", raising=False)
    llm = _llm()
    with patch("main.get_llm_client", return_value=llm):
        resp = await client.post("/analyze", json={"turns": FIXTURE_TURNS})
    assert resp.status_code == 200
    assert llm.complete.call_count == 1
    assert all(t["emotion"] is None for t in resp.json()["per_turn"])


@pytest.mark.anyio
async def test_analyze_adds_emotion_per_turn_when_flag_on(client, monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TEXT_EMOTION", "1")
    llm = _llm()
    with patch("main.get_llm_client", return_value=llm):
        resp = await client.post("/analyze", json={"turns": FIXTURE_TURNS})
    assert resp.status_code == 200
    assert llm.complete.call_count == 2
    per_turn = resp.json()["per_turn"]
    assert [t["emotion"]["label"] for t in per_turn] == ["sadness"] * 12
    assert per_turn[0]["emotion"]["confidence"] == pytest.approx(0.7)
    assert per_turn[0]["heat"] is not None      # the main analysis is untouched


@pytest.mark.anyio
async def test_analyze_survives_a_failing_emotion_call(client, monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TEXT_EMOTION", "1")
    m = MagicMock()

    def complete(system, user, **kwargs):
        if system == te.SYSTEM_PROMPT:
            raise RuntimeError("provider down")
        return FIXTURE_LLM_JSON
    m.complete.side_effect = complete
    with patch("main.get_llm_client", return_value=m):
        resp = await client.post("/analyze", json={"turns": FIXTURE_TURNS})
    assert resp.status_code == 200
    assert all(t["emotion"] is None for t in resp.json()["per_turn"])

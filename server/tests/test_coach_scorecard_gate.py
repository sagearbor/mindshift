"""The coach scorecard gate: the committed fixtures replayed through the REAL
server (local uvicorn, main.app) with the coach LLM answered only from the
committed cache (server/tests/fixtures/scorecard/llm_cache: real model
replies, recorded once). No network, no key, no tsx, no private audio.

Invariants that must never regress:

* no raw diarization label ("Speaker B") in any coach line, no empty line;
* voiced lines respect the quiet-coach gap (coach_gate.SpeakGate);
* a text-less transcript produces no nudge and no LLM call;
* the same input gives the same lines, run after run, and they match the
  pinned snapshot (expected.json).

When a prompt or routing change is INTENDED, the replay misses the cache (or
differs from the snapshot) and this fails on purpose. Re-record and re-pin
(a few cents), then read the diff of expected.json like any other change:

    python scripts/coach_scorecard.py --committed-only --record --write-expected
"""

from __future__ import annotations

import json
import math

import pytest

from recreplay import scorecard as sc

RERECORD = "python scripts/coach_scorecard.py --committed-only --record --write-expected"
SPEED = 16.0


def _run(fx: sc.Fixture) -> dict:
    return sc.run_fixture(fx, cache_root=None, model=sc.DEFAULT_MODEL, record=False, speed=SPEED)


@pytest.fixture(scope="module")
def fixtures() -> dict[str, sc.Fixture]:
    return {f.name: f for f in sc.discover(None)}


@pytest.fixture(scope="module")
def rows(fixtures) -> dict[str, dict]:
    return {name: _run(fx) for name, fx in fixtures.items()}


def test_committed_set_is_what_the_gate_expects(fixtures):
    assert {"scripted_triggers", "empty_transcript", "scene_couple_escalation", "scene_family3", "scene_meeting4",
            "family_real", "poker6_real"} <= set(fixtures)
    assert all(f.kind == "dump" and f.group == "committed" for f in fixtures.values())


def test_every_fixture_replays_completely_from_the_cache(rows):
    for name, r in rows.items():
        assert r["status"] == "ok", (
            f"{name}: {r['status']} - {r.get('status_reason')}\n"
            f"If a coach prompt or the routing changed on purpose, re-record and re-pin:\n    {RERECORD}")
        assert r["llm"]["offline_misses"] == 0 and r["llm"]["errors"] == 0


def test_the_gate_is_not_vacuous(rows):
    r = rows["scripted_triggers"]
    assert r["llm"]["calls"] >= 5, "the scripted argument no longer reaches the coach LLM"
    assert r["counts"]["voiced"] >= 1 and r["counts"]["shown"] >= 1


def test_no_label_leaks_and_no_empty_lines(rows):
    for name, r in rows.items():
        leaks = [n["text"] for n in r["nudge_list"] if n["label_leak"]]
        assert leaks == [], f"{name}: a raw speaker label reached the wearer: {leaks}"
        assert r["empty_nudges"] == 0, f"{name}: an empty coach line was sent"


def test_voiced_lines_stay_under_the_quiet_coach_cap(rows):
    for name, r in rows.items():
        cap = r["quiet_cap"]
        assert cap["violations"] == 0, f"{name}: voiced lines {cap['voiced_gaps_s']} s apart, minimum {cap['min_gap_s']}"
        most = math.floor(r["duration_s"] / cap["min_gap_s"]) + 1
        assert r["counts"]["voiced"] <= most, f"{name}: {r['counts']['voiced']} voiced lines in {r['duration_s']} s"


def test_text_less_turns_get_no_nudge_and_no_llm_call(rows):
    r = rows["empty_transcript"]
    assert r["turns"]["sent"] == 3 and r["turns"]["empty_text"] == 3
    assert r["nudge_list"] == [] and r["llm"]["calls"] == 0
    for name, other in rows.items():
        assert other["nudges_on_empty_turns"] == 0, f"{name}: a line answered a turn with no words"


def test_same_input_same_lines(fixtures, rows):
    again = _run(fixtures["scripted_triggers"])
    one = sc.stable({"fixtures": [rows["scripted_triggers"]]})
    two = sc.stable({"fixtures": [again]})
    assert one == two


def test_lines_match_the_pinned_snapshot(rows):
    expected = json.loads((sc.COMMITTED / "expected.json").read_text())
    current = sc.stable({"fixtures": sorted(rows.values(), key=lambda r: r["name"])})
    want = {"fixtures": sorted(expected["fixtures"], key=lambda r: r["name"])}
    assert current == want, f"the coach's lines changed. If intended, re-pin and review the diff:\n    {RERECORD}"


# -- the measuring code itself (pure) ----------------------------------------

def _bundle(lines, *, duration=200.0):
    turns = [
        {"turn_uid": "u0", "speaker": "Speaker A", "is_self": True, "text": "You never listen to me.",
         "start_time": 10.0, "end_time": 13.0, "sent_at_audio_s": 13.5},
        {"turn_uid": "u1", "speaker": "Speaker B", "is_self": False, "text": "Why are you shouting at me?",
         "start_time": 20.0, "end_time": 23.0, "sent_at_audio_s": 23.5},
        {"turn_uid": "u2", "speaker": "Unknown", "is_self": None, "text": "", "start_time": 40.0, "end_time": 41.0,
         "sent_at_audio_s": 41.5},
    ]
    events = [{"at_s": at, "event": {"type": "suggestion", "kind": kind, "utterance_text": turns[i]["text"],
                                     "speaker": turns[i]["speaker"], "suggestions": [text], "importance": 85,
                                     "speak": speak}} for at, i, kind, text, speak in lines]
    return {
        "name": "unit", "audio": {"duration_s": duration}, "settings": {"speed": 1.0, "mode": "earpiece"},
        "identity": {"wearer_label": "Speaker A"}, "annotations": [], "known_speakers": 2,
        "stt": {"turns": [{"speaker": "Speaker A", "start_time": 10.0, "end_time": 13.0, "text": ""},
                          {"speaker": "Speaker B", "start_time": 20.0, "end_time": 30.0, "text": ""}]},
        "phone": {"sent": turns, "haptics": [{"atSec": 14.0, "level": 2, "code": "H"}, {"atSec": 50.0, "level": 1, "code": "K"}]},
        "server": {"events": events, "llm": {"hits": len(lines), "misses": 0, "offline_misses": 0}},
    }


def _measure(bundle):
    with sc.production_env():       # the suite's conftest switches the coach gates off
        return sc.measure(bundle)


def test_measure_counts_channels_direction_and_timing():
    r = _measure(_bundle([(14.5, 0, "nudge", "Soften your tone", True), (24.0, 1, "response", "Answer calmly", False)]))
    assert r["counts"] == {"voiced": 1, "buzz": 1, "shown": 1, "positive": 1}
    assert r["nudges"] == 2 and r["nudges_per_10min"] == 6.0
    voiced = next(n for n in r["nudge_list"] if n["channel"] == "voiced")
    assert voiced["addressed"] == "wearer" and voiced["during"] == "silence" and voiced["latency_ms"] == 1500.0
    shown = next(n for n in r["nudge_list"] if n["channel"] == "shown")
    assert shown["addressed"] == "other" and shown["during"] == "other"
    assert r["speakers"]["phone_labels"] == 2 and r["speakers"]["known"] == 2 and r["speakers"]["unknown_turns"] == 1
    assert r["identity"] == {"wearer_turns": 1, "wearer_recognised": 1, "false_self": 0, "false_self_at_s": [],
                             "first_recognised_s": 13.5}
    assert r["status"] == "ok"


def test_a_guessed_wearer_is_not_treated_as_ground_truth():
    b = _bundle([(14.5, 0, "nudge", "Soften your tone", True)])
    b["identity"]["method"] = "fallback-most-talk"
    r = _measure(b)
    assert r["wearer_known"] is False and r["identity"] is None
    voiced = next(n for n in r["nudge_list"] if n["channel"] == "voiced")
    assert voiced["during"] == "unknown" and voiced["addressed"] == "wearer" and voiced["addressed_basis"] == "phone"


def test_measure_flags_leaks_repeats_empty_lines_and_gap_breaks():
    r = _measure(_bundle([(14.5, 0, "nudge", "Let Speaker B finish", True), (24.0, 1, "response", "let speaker b finish!", True),
                            (42.0, 2, "response", "", False)]))
    assert r["label_leaks"] == 2 and r["duplicate_nudges"] == 1 and r["empty_nudges"] == 1
    assert r["nudges_on_empty_turns"] == 1
    assert r["quiet_cap"]["violations"] == 1 and r["quiet_cap"]["min_voiced_gap_s"] == 10.0


def test_a_cache_miss_makes_the_row_incomplete_and_keeps_it_out_of_the_pool():
    b = _bundle([(14.5, 0, "nudge", "Soften your tone", True)])
    b["server"]["llm"] = {"hits": 1, "misses": 1, "offline_misses": 1}
    miss = _measure(b)
    ok = _measure(_bundle([(14.5, 0, "nudge", "Soften your tone", True)]))
    ok["moments"] = {"hits": 1, "total": 3, "chance_hits": 0.2, "window_s": 6.0}
    assert miss["status"] == "incomplete" and "no cached reply" in miss["status_reason"]
    card = sc.assemble([{**miss, "name": "m", "group": "owner"}, {**ok, "name": "k", "group": "owner"}],
                       model="m", record=False, command="x")
    assert card["pooled"]["fixtures"] == 1
    assert [s["name"] for s in card["not_in_pooled"]] == ["m"]
    assert "m" in sc.render_html(card) and "<svg" in sc.render_html(card)


def test_production_env_drops_stray_coach_flags_and_restores_them(monkeypatch):
    import os

    monkeypatch.setenv("MINDSHIFT_SPEAK_GATE", "0")
    monkeypatch.setenv("MINDSHIFT_TRIGGER_GATE", "0")
    with sc.production_env({"MINDSHIFT_SPEAK_MIN_GAP_S": "45"}):
        assert "MINDSHIFT_SPEAK_GATE" not in os.environ and "MINDSHIFT_TRIGGER_GATE" not in os.environ
        assert os.environ["MINDSHIFT_SPEAK_MIN_GAP_S"] == "45"
    assert os.environ["MINDSHIFT_SPEAK_GATE"] == "0" and "MINDSHIFT_SPEAK_MIN_GAP_S" not in os.environ


def test_inbox_recordings_that_were_never_frozen_are_named_not_dropped(tmp_path):
    for d in ("fixtures/a1", "inbox/a1", "inbox/yt_x", "inbox/yt_y", "inbox/clip30_z"):
        (tmp_path / d).mkdir(parents=True)
    u = sc.unfrozen_inbox(tmp_path)
    assert u["count"] == 3 and u["by_prefix"] == {"yt": 2, "clip30": 1} and "a1" not in u["names"]
    card = sc.assemble([], model="m", record=False, command="x", unfrozen=u)
    assert "3 inbox recordings were not replayed" in sc.render_html(card)

"""Offline speak-gate replay (scripts/recreplay/speak_replay.py): pure, no LLM.

``replay_speak`` re-runs the speak gate's TIMING rules over a stored stream of
coach lines, so a policy can be scored from caches without an LLM call.
"""

import pytest

import coach_gate as cg
from recreplay.speak_replay import (BestLine, GateLine, contention, hindsight_best, lines_from_bundle,
                                    parse_policy, replay_speak, summarize)

OFF = BestLine()
HOLD = BestLine(mode="hold", hold_s=6.0, hold_below=90)
PREEMPT = BestLine(mode="preempt", preempt_min=90, preempt_prev_below=85, preempt_gap_s=20.0)


def L(t, imp, eligible=True, latency=1.0):
    return GateLine(turn_end_s=t, importance=imp, eligible=eligible, arrive_s=t + latency)


def spoken(lines, best, gap=60.0):
    return [i for i, d in enumerate(replay_speak(lines, min_gap_s=gap, best=best)) if d.speak]


# --- mode off = the shipped first-come gate ---------------------------------

def test_off_is_first_come_first_served():
    lines = [L(20, 80), L(27, 85), L(33, 88), L(75, 92), L(105, 85), L(135, 85)]
    out = replay_speak(lines, min_gap_s=60.0, best=OFF)
    assert [d.speak for d in out] == [True, False, False, False, True, False]
    assert [d.why for d in out] == ["pass", "gap", "gap", "gap", "pass", "gap"]
    assert out[0].heard_s == 21.0  # spoken as soon as the line arrives


def test_ineligible_lines_never_speak_and_never_start_a_gap():
    lines = [L(10, 95, eligible=False), L(12, 80)]
    out = replay_speak(lines, min_gap_s=60.0, best=OFF)
    assert [d.speak for d in out] == [False, True]
    assert out[0].why == "ineligible"


def test_off_matches_speakgate_passes_on_a_random_stream():
    import random
    rng = random.Random(7)
    gate = cg.SpeakGate(enabled=True, min_importance=80, min_gap_s=60.0, min_words=3, unknown_cap=72)
    t, lines, want, last = 0.0, [], [], None
    for _ in range(400):
        t += rng.uniform(1, 40)
        imp = rng.choice([55, 70, 72, 80, 82, 85, 88, 92])
        ok, _why = gate.passes(imp, wearer_unknown=False, turn_text="one two three four",
                               turn_duration_s=3.0, now_s=t, last_spoken_s=last)
        if ok:
            last = t
        want.append(ok)
        lines.append(L(t, imp, eligible=imp >= 80))
    assert [d.speak for d in replay_speak(lines, min_gap_s=60.0, best=OFF)] == want


# --- hold: a borderline line waits a few seconds for a better one ------------

def test_hold_lets_a_higher_line_take_the_slot():
    # 80 at 20 s would be spoken first-come; 88 arrives inside the hold window.
    lines = [L(20, 80), L(24, 88)]
    out = replay_speak(lines, min_gap_s=60.0, best=HOLD)
    assert [d.speak for d in out] == [False, True]
    assert out[0].why == "outranked"
    # the winner is heard at the ORIGINAL deadline (20 + 6), never later
    assert out[1].heard_s == 26.0


def test_hold_speaks_the_held_line_at_the_deadline_when_nothing_better_comes():
    out = replay_speak([L(20, 80), L(40, 95)], min_gap_s=60.0, best=HOLD)
    assert out[0].speak and out[0].heard_s == 26.0 and out[0].why == "pass_held"
    assert not out[1].speak and out[1].why == "gap"


def test_hold_does_not_delay_a_line_at_or_above_the_immediate_bar():
    out = replay_speak([L(20, 92)], min_gap_s=60.0, best=HOLD)
    assert out[0].speak and out[0].heard_s == 21.0


def test_a_top_line_arriving_during_a_hold_is_spoken_at_once():
    out = replay_speak([L(20, 80), L(22, 95)], min_gap_s=60.0, best=HOLD)
    assert [d.speak for d in out] == [False, True]
    assert out[1].heard_s == 23.0


def test_hold_keeps_an_equal_or_lower_line_out():
    out = replay_speak([L(20, 85), L(23, 85), L(24, 82)], min_gap_s=60.0, best=HOLD)
    assert [d.speak for d in out] == [True, False, False]
    assert out[1].why == out[2].why == "held_better"


def test_a_line_that_arrives_after_the_deadline_does_not_replace():
    # turn ends inside the window but the model answers after the deadline
    out = replay_speak([L(20, 80), L(25, 88, latency=2.0)], min_gap_s=60.0, best=HOLD)
    assert [d.speak for d in out] == [True, False]


def test_gap_after_a_held_line_counts_from_when_it_was_heard():
    out = replay_speak([L(20, 80), L(82, 85)], min_gap_s=60.0, best=HOLD)
    # heard at 26 -> 82 is only 56 s later
    assert [d.speak for d in out] == [True, False]


def test_hold_never_speaks_more_lines_than_first_come():
    import random
    rng = random.Random(3)
    for _ in range(300):
        t, lines = 0.0, []
        for _ in range(rng.randint(1, 40)):
            t += rng.uniform(0.5, 45)
            lines.append(L(t, rng.choice([60, 72, 80, 82, 85, 88, 90, 95]),
                           eligible=rng.random() < 0.8, latency=rng.uniform(0.3, 3)))
        n_off = len(spoken(lines, OFF))
        for hold_s in (3.0, 6.0, 10.0):
            n = len(spoken(lines, BestLine(mode="hold", hold_s=hold_s, hold_below=90)))
            assert n <= n_off


# --- preempt: a top line may break the gap once, and pays the slot back ------

def test_preempt_speaks_a_top_line_inside_the_gap_after_a_weak_one():
    lines = [L(20, 80), L(75, 92), L(105, 85), L(135, 85), L(141, 85)]
    out = replay_speak(lines, min_gap_s=60.0, best=PREEMPT)
    # 92 pre-empts (55 s after an 80); the borrowed slot is paid back: the next
    # ordinary line must be 2 x 60 s after the line that was pre-empted over.
    assert [d.speak for d in out] == [True, True, False, False, True]
    assert out[1].why == "pass_preempt" and out[2].why == "gap"


def test_preempt_needs_the_hard_minimum_gap_and_a_weak_previous_line():
    assert spoken([L(20, 80), L(35, 95)], PREEMPT) == [0]          # 15 s < 20 s
    assert spoken([L(20, 85), L(60, 95)], PREEMPT) == [0]          # previous was not weak
    assert spoken([L(20, 80), L(60, 88)], PREEMPT) == [0]          # not a top line


def test_preempt_cannot_chain():
    out = replay_speak([L(20, 80), L(45, 92), L(70, 95)], min_gap_s=60.0, best=PREEMPT)
    assert [d.speak for d in out] == [True, True, False]


def test_preempt_long_run_rate_stays_at_one_per_gap():
    import random
    rng = random.Random(11)
    for _ in range(200):
        t, lines = 0.0, []
        for _ in range(60):
            t += rng.uniform(0.5, 30)
            lines.append(L(t, rng.choice([80, 82, 85, 90, 95])))
        got = [lines[i].turn_end_s for i in spoken(lines, PREEMPT)]
        # long-run rate: n lines need at least (n - 2) x gap seconds
        for i in range(len(got)):
            for j in range(i + 1, len(got)):
                assert (j - i + 1) <= (got[j] - got[i]) / 60.0 + 2 + 1e-9


# --- analysis helpers ---------------------------------------------------------

def test_contention_counts_the_lines_that_outrank_the_slot_holder():
    lines = [L(20, 80), L(27, 85), L(33, 80), L(75, 92), L(105, 85)]
    c = contention(lines, min_gap_s=60.0)
    assert (c["eligible"], c["spoken"], c["gap_muted"], c["outranked"]) == (5, 2, 3, 2)
    assert c["outranked_lag_s"] == [7.0, 55.0]


def test_hindsight_best_is_a_ceiling_at_the_same_count():
    lines = [L(20, 80), L(27, 85), L(33, 88), L(75, 92), L(105, 85), L(135, 85)]
    pick = hindsight_best(lines, min_gap_s=60.0, max_lines=2)
    assert pick == {3, 5}  # 92 at 75 s + 85 at 135 s
    ts = sorted(lines[i].turn_end_s for i in pick)
    assert all(b - a >= 60.0 for a, b in zip(ts, ts[1:]))


def test_parse_policy():
    assert parse_policy("off") == BestLine()
    assert parse_policy("hold:6") == BestLine(mode="hold", hold_s=6.0)
    assert parse_policy("hold:6:101").hold_below == 101
    assert parse_policy("preempt:88:90:30") == BestLine(mode="preempt", preempt_min=88, preempt_prev_below=90, preempt_gap_s=30.0)
    with pytest.raises(ValueError):
        parse_policy("bucket")


def _bundle(turns, lines):
    return {"name": "x", "audio": {"duration_s": 150.0},
            "server": {"sent": [{"turn": {"type": "turn_local", "turn_uid": f"u{i}", "is_self": s, "text": "one two three four five",
                                          "start_time": e - 4.0, "end_time": e}} for i, (e, s) in enumerate(turns)]},
            "score": {"lines": [{"source": "server", "kind": "response", "turn_uid": f"u{i}", "importance": imp}
                                for i, imp in lines]}}


def test_lines_from_bundle_applies_every_gate_check_but_the_gap(monkeypatch):
    for k in ("MINDSHIFT_SPEAK_MIN_IMPORTANCE", "MINDSHIFT_SPEAK_MIN_GAP_S", "MINDSHIFT_SPEAK_MIN_WORDS", "MINDSHIFT_SPEAK_UNKNOWN_CAP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MINDSHIFT_SPEAK_GATE", "1")
    b = _bundle([(20, False), (27, True), (33, None), (75, False)], [(0, 80), (1, 70), (2, 95), (3, 92)])
    got = lines_from_bundle(b)
    # below the bar, and an unknown wearer capped at 72, are ineligible; gap-muted lines stay eligible
    assert [(g.turn_end_s, g.importance, g.eligible) for g in got] == [(20.0, 80, True), (27.0, 70, False), (33.0, 95, False), (75.0, 92, True)]
    s = summarize({"x": (got, 150.0)}, {"off": BestLine(), "preempt": parse_policy("preempt")}, min_gap_s=60.0)
    assert s["policies"]["off"]["spoken"] == 1 and s["policies"]["preempt"]["spoken"] == 2
    assert s["contention"]["outranked"] == 1 and s["policies"]["hindsight (ceiling)"]["mean_importance"] == 92.0

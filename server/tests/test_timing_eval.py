"""WHEN-to-nudge research tooling (scripts/recreplay/timing_signals.py and
timing_eval.py): the causal turn features, the named signals, and the
chance-adjusted scoring. Pure functions, synthetic turns, no files, no LLM."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from recreplay import timing_eval as te  # noqa: E402
from recreplay import timing_signals as ts  # noqa: E402


def _t(start, end, text="one two three four", speaker="A", ident="other", rms=-30.0, heat=None):
    return ts.Turn(start=start, end=end, text=text, speaker=speaker, ident=ident, rms_dbfs=rms, instant_heat=heat)


def _feed(turns):
    tr = ts.TimingTracker()
    return [tr.observe(t) for t in turns]


def test_wearer_louder_needs_a_confirmed_wearer_and_a_session_baseline():
    calm = [_t(i * 5.0, i * 5.0 + 4.0, speaker="A" if i % 2 else "B") for i in range(4)]
    f = _feed(calm + [_t(20.0, 24.0, speaker="W", ident="self", rms=-26.0)])[-1]
    assert f["rms_d_session"] == pytest.approx(4.0)
    assert "wearer_louder" in ts.signals(f)
    # the same loud turn from someone else, or from an unknown voice, is not the wearer's
    for ident in ("other", "unknown"):
        g = _feed(calm + [_t(20.0, 24.0, speaker="X", ident=ident, rms=-26.0)])[-1]
        assert "wearer_louder" not in ts.signals(g)
    # no baseline yet (fewer than 3 earlier turns): the change is unknown, never assumed
    h = _feed(calm[:2] + [_t(10.0, 14.0, speaker="W", ident="self", rms=-10.0)])[-1]
    assert h["rms_d_session"] is None
    assert "wearer_louder" not in ts.signals(h)


def test_features_are_causal_a_later_turn_never_changes_an_earlier_one():
    turns = [_t(0, 4), _t(5, 9, speaker="W", ident="self"), _t(10, 14), _t(15, 19, speaker="W", ident="self", rms=-20.0)]
    full = _feed(turns)
    for k in range(1, len(turns)):
        assert _feed(turns[:k]) == full[:k]


def test_wearer_floor_grows_across_wearer_turns_and_resets_on_a_real_reply():
    f = _feed([
        _t(0, 10, speaker="W", ident="self"),
        _t(10.5, 20, speaker="W", ident="self"),
        _t(20.2, 21.0, text="mhm", speaker="A"),            # a short try does not end the floor
        _t(21.2, 30, speaker="W", ident="self"),
        _t(30.5, 34, speaker="A"),                          # a real reply does
        _t(35, 38, speaker="W", ident="self"),
    ])
    assert [x["floor_s"] for x in f] == [10.0, 20.0, 0.0, 30.0, 0.0, 3.0]
    assert f[3]["sandwich_s"] == pytest.approx(0.8)
    assert "sandwich" in ts.signals(f[3])
    assert "floor_long" in ts.signals(f[3]) and "floor_long" not in ts.signals(f[5])


def test_question_left_unanswered():
    f = _feed([
        _t(0, 3, text="Why did you tell her that?", speaker="A"),
        _t(3.5, 4, text="Whatever.", speaker="W", ident="self"),
    ])
    assert f[1]["q_unanswered"] is True
    g = _feed([
        _t(0, 3, text="Why did you tell her that?", speaker="A"),
        _t(3.5, 8, text="Because she asked me directly and I did not want to lie.", speaker="W", ident="self"),
    ])
    assert g[1]["q_unanswered"] is False


def _item(fire_times, anchors, dur=600.0, judge=None):
    rows = [{"i": i, "fire_t": t, "text": "x", "judge_a": (judge or {}).get(i), "judge_b": None}
            for i, t in enumerate(fire_times)]
    return {"rows": rows, "anchors": anchors, "pre_s": 1.5, "window_s": 6.0, "dur": dur}


def test_lift_is_hits_minus_the_same_fire_train_at_random_offsets():
    # one fire right after each of 3 moments in 10 minutes: every moment hit, chance tiny
    it = _item([102.0, 302.0, 502.0], [100.0, 300.0, 500.0])
    s = te.summarize([te.item_counts(it, [0, 1, 2])])
    assert s["hit_rate"] == 1.0
    assert s["chance_hit_rate"] == pytest.approx(3 * 7.5 / 600.0, abs=0.01)
    assert s["lift"] > 0.9
    # a fire every 5 s hits everything, and so does the shifted train: lift 0
    dense = _item([float(t) for t in range(0, 600, 5)], [100.0, 300.0, 500.0])
    d = te.summarize([te.item_counts(dense, list(range(120)))])
    assert d["hit_rate"] == 1.0 and d["lift"] == pytest.approx(0.0, abs=1e-9)


def test_judge_precision_is_measured_against_the_base_rate_of_judged_turns():
    it = _item([10.0, 20.0, 30.0, 40.0], [], judge={0: 3, 1: 1, 2: 2, 3: 0})
    s = te.summarize([te.item_counts(it, [0, 1])])
    assert s["j_base"] == 0.5 and s["j_precision"] == 0.5 and s["j_prec_lift"] == 0.0
    assert te.summarize([te.item_counts(it, [0, 2])])["j_prec_lift"] == 0.5


def test_good_moment_needs_every_available_judge_and_is_unknown_without_one():
    assert te.good_moment({"judge_a": 2, "judge_b": 3}) is True
    assert te.good_moment({"judge_a": 3, "judge_b": 1}) is False
    assert te.good_moment({"judge_a": None, "judge_b": None}) is None


def test_gap_keeps_the_first_fire_and_drops_those_too_soon_after():
    rows = [{"fire_t": t} for t in (10.0, 20.0, 45.0, 50.0, 80.0)]
    assert te.with_gap(rows, [0, 1, 2, 3, 4], 30.0) == [0, 2, 4]
    assert te.with_gap(rows, [0, 1, 2], 0.0) == [0, 1, 2]


def test_auc_handles_ties_and_empty_classes():
    assert te.auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert te.auc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert te.auc([], [1.0]) is None


def test_eval_only_corpora_are_never_in_the_tuning_split():
    splits = {"dev": ["ami_TS3004a", "confer_20111031_seq1", "sbcsae_SBC010"], "held_out": ["ami_ES2003a"]}
    assert te._split_of("ami_TS3004a", splits) == "dev"
    assert te._split_of("confer_20111031_seq1", splits) == "extra"
    assert te._split_of("sbcsae_SBC010", splits) == "extra"
    assert te._split_of("ami_ES2003a", splits) == "test"
    assert te._split_of("yt_abc", splits) == "dev"


def test_llm_gate_reply_is_parsed_or_reported_missing_never_invented():
    assert te._parse_gate('{"score": 72, "trigger": "heat"}') == {"score": 72, "trigger": "heat"}
    assert te._parse_gate("no json here") is None
    assert te._parse_gate('{"trigger": "heat"}') is None

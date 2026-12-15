"""Loose, language-agnostic coach trigger (MINDSHIFT_TRIGGER_LOOSE, default OFF).

The shipped trigger is an English word list plus the 45 s floor and a direct
question. The loose trigger adds a call to the coach LLM from signals that
do not depend on the language: how loud the turn is against the session so
far, a cut-in, or simply a turn end after a minimum gap. It only decides
whether to ASK the model; prompt v4 may still answer with silence and the
speak gate is unchanged.
"""

import coach_trigger as ct


def _state():
    return ct.LooseState()


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("MINDSHIFT_TRIGGER_LOOSE", raising=False)
    assert ct.loose_mode() == ""
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "nonsense")
    assert ct.loose_mode() == ""
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "Turn")
    assert ct.loose_mode() == "turn"


def test_off_never_fires_and_keeps_no_history(monkeypatch):
    monkeypatch.delenv("MINDSHIFT_TRIGGER_LOOSE", raising=False)
    st = _state()
    for i in range(10):
        assert not ct.loose_evaluate(st, end_s=10.0 * i, rms_dbfs=-10.0, cut_in=True)
    assert st.loud == []


def test_turn_mode_fires_on_any_turn_after_the_gap(monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "turn")
    st = _state()
    assert ct.loose_evaluate(st, end_s=5.0, rms_dbfs=None, cut_in=False)
    st.note_call(5.0)
    assert not ct.loose_evaluate(st, end_s=12.0, rms_dbfs=None, cut_in=False)   # 7 s < 15 s
    assert ct.loose_evaluate(st, end_s=20.5, rms_dbfs=None, cut_in=False)


def test_gap_counts_calls_made_by_the_shipped_triggers_too(monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "turn")
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE_GAP_S", "30")
    st = _state()
    st.note_call(100.0)                       # e.g. a heated-words call
    assert not ct.loose_evaluate(st, end_s=120.0, rms_dbfs=None, cut_in=False)
    assert ct.loose_evaluate(st, end_s=131.0, rms_dbfs=None, cut_in=False)


def test_prosody_mode_needs_a_loud_turn_or_a_cut_in(monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "prosody")
    st = _state()
    for i, db in enumerate([-30.0, -31.0, -29.5, -30.5]):
        assert not ct.loose_evaluate(st, end_s=20.0 * i, rms_dbfs=db, cut_in=False)
    assert not ct.loose_evaluate(st, end_s=100.0, rms_dbfs=-28.5, cut_in=False)   # +1.5 dB: not enough
    assert ct.loose_evaluate(st, end_s=120.0, rms_dbfs=-26.0, cut_in=False)        # >= +3 dB over the median
    assert ct.loose_evaluate(st, end_s=140.0, rms_dbfs=-30.0, cut_in=True)         # cut-in alone


def test_prosody_mode_needs_three_earlier_turns_for_loudness(monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "prosody")
    st = _state()
    assert not ct.loose_evaluate(st, end_s=1.0, rms_dbfs=-30.0, cut_in=False)
    assert not ct.loose_evaluate(st, end_s=20.0, rms_dbfs=-10.0, cut_in=False)   # only one earlier turn


def test_periodic_mode_fires_only_while_recently_elevated(monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "periodic")
    st = _state()
    for i in range(4):
        assert not ct.loose_evaluate(st, end_s=10.0 * i, rms_dbfs=-30.0, cut_in=False)
    assert ct.loose_evaluate(st, end_s=50.0, rms_dbfs=-25.0, cut_in=False)   # loud now
    st.note_call(50.0)
    assert not ct.loose_evaluate(st, end_s=60.0, rms_dbfs=-30.0, cut_in=False)   # inside the 30 s period
    assert ct.loose_evaluate(st, end_s=80.5, rms_dbfs=-30.0, cut_in=False)       # calm turn, still within 45 s of the loud one
    st.note_call(80.5)
    assert not ct.loose_evaluate(st, end_s=130.0, rms_dbfs=-30.0, cut_in=False)  # the heat is 80 s old


def test_loudness_history_is_bounded(monkeypatch):
    monkeypatch.setenv("MINDSHIFT_TRIGGER_LOOSE", "prosody")
    st = _state()
    for i in range(1000):
        ct.loose_evaluate(st, end_s=float(i), rms_dbfs=-30.0, cut_in=False)
    assert len(st.loud) <= ct.LOOSE_HISTORY


def test_is_cut_in():
    # (speaker, start, end) oldest first; the answered turn last
    assert ct.is_cut_in([("A", 0.0, 5.0), ("B", 4.6, 7.0)])
    assert ct.is_cut_in([("A", 0.0, 5.0), ("B", 5.05, 7.0)])
    assert not ct.is_cut_in([("A", 0.0, 5.0), ("B", 5.6, 7.0)])
    assert not ct.is_cut_in([("A", 0.0, 5.0), ("A", 4.9, 7.0)])          # same voice continuing
    assert not ct.is_cut_in([("Unknown", 0.0, 5.0), ("Unknown", 4.9, 7.0)])
    assert not ct.is_cut_in([("B", 4.6, 7.0)])

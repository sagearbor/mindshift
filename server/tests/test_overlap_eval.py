"""Overlapped-speech research tooling (scripts/recreplay/overlap_signals.py and
overlap_eval.py): truth labels, talk-over events, the transcript and audio
signals, causal event firing and the chance-adjusted scoring. Pure functions,
synthetic input, no files, no model."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from recreplay import overlap_eval as oe  # noqa: E402
from recreplay import overlap_signals as osig  # noqa: E402


def test_window_labels_need_a_quarter_second_of_two_voices():
    spk = {"A": [[0.0, 2.0]], "B": [[1.0, 1.2], [1.5, 3.0]]}
    lab = osig.window_labels(spk, 3.0)
    # windows: [0,.5) [.5,1) [1,1.5) [1.5,2) [2,2.5) [2.5,3)
    assert lab["overlap_s"].round(2).tolist() == [0.0, 0.0, 0.2, 0.5, 0.0, 0.0]
    assert lab["label"].tolist() == [False, False, False, True, False, False]
    assert (lab["speech_s"] >= 0.25).all()


def test_talkover_event_needs_a_real_turn_over_someone_with_time_left():
    base = {"A": [[0.0, 10.0]]}
    assert osig.talkover_events({**base, "B": [[4.0, 6.0]]}) == [4.0]
    assert osig.talkover_events({**base, "B": [[4.0, 5.0]]}) == []          # a 1 s interjection is not a talk-over
    assert osig.talkover_events({**base, "B": [[9.5, 12.0]]}) == []         # A was nearly done: a normal hand-over
    assert osig.talkover_events({**base, "B": [[4.0, 6.0]]}, only="A") == []  # A did not start over anyone
    # events closer than the merge window collapse into the first
    assert osig.talkover_events({**base, "B": [[2.0, 3.6]], "C": [[3.0, 5.0]]}) == [2.0]


def test_merge_intervals_joins_words_across_small_gaps():
    assert osig.merge_intervals([(0.0, 0.4), (0.5, 0.9), (2.0, 2.2)], 0.3) == [[0.0, 0.9], [2.0, 2.2]]


def _w(start, end, spk, word="word", conf=0.9):
    return {"start": start, "end": end, "speaker": spk, "word": word, "confidence": conf}


def test_speaker_change_times_use_the_gap_between_words():
    words = [_w(0.0, 0.5, 0), _w(0.6, 1.0, 1), _w(2.0, 2.5, 0), _w(2.4, 2.9, 1)]
    assert osig.speaker_change_times(words, 0.2) == [0.6, 2.4]
    assert osig.speaker_change_times(words, 0.0) == [2.4]       # only the intersecting pair
    assert osig.speaker_change_times([_w(0, 1, 0), _w(1.05, 2, 0)], 0.2) == []


def test_transcript_window_features_are_causal():
    words = [_w(0.0, 0.5, 0), _w(0.6, 1.0, 1, conf=0.4), _w(1.1, 1.4, 0)]
    X = osig.transcript_window_features(words, 4.0)
    names = osig.TRANSCRIPT_FEATURES
    assert X.shape == (8, len(names))
    k = {n: i for i, n in enumerate(names)}
    assert X[0, k["chg_any"]] == 0                 # window [0, 0.5): the change at 0.6 has not happened yet
    assert X[1, k["chg_tight"]] == 1               # ... it is visible once the window ends after it
    assert X[2, k["aba"]] == 1                     # 0 -> 1 -> 0
    assert X[2, k["conf_min"]] == pytest.approx(0.4)
    assert X[7, k["n_words"]] == 0                 # 2.5 s later the words have left the look-back
    later = osig.transcript_window_features(words + [_w(3.0, 3.4, 1)], 4.0)
    assert np.array_equal(later[:5], X[:5])        # a later word never changes earlier windows


def _tone(f0s, dur=1.0, sr=osig.SR):
    t = np.arange(int(dur * sr)) / sr
    x = np.zeros_like(t)
    for f0 in f0s:
        for h in range(1, 9):
            x += np.sin(2 * np.pi * f0 * h * t) / h
    return (0.1 * x / len(f0s)).astype(np.float32)


def test_second_pitch_salience_rises_when_two_voices_sound_together():
    k = {n: i for i, n in enumerate(osig.FRAME_FEATURES)}
    one = osig.frame_features(_tone([120.0]))
    two = osig.frame_features(_tone([120.0, 205.0]))
    assert one.shape[1] == len(osig.FRAME_FEATURES)
    assert abs(float(np.median(one[:, k["f0_1"]])) - 120.0) < 8.0
    assert float(np.median(two[:, k["sal2"]])) > 1.5 * float(np.median(one[:, k["sal2"]]))
    assert float(np.median(two[:, k["resid"]])) > float(np.median(one[:, k["resid"]]))


def test_audio_window_features_have_one_row_per_window_and_only_look_back():
    x = np.concatenate([_tone([120.0], 2.0), _tone([120.0, 205.0], 2.0)])
    ff = osig.frame_features(x)
    W = osig.audio_window_features(ff, 4.0)
    assert W.shape == (8, len(osig.audio_window_names()))
    head = osig.audio_window_features(osig.frame_features(x[: 2 * osig.SR]), 2.0)
    assert np.allclose(W[:3], head[:3], atol=1e-4)   # the first windows do not depend on later audio


def test_events_fire_causally_once_per_run_with_a_refractory_gap():
    pos = np.array([0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
    assert osig.events_from_windows(pos, min_run=2, refractory_s=3.0) == [1.5, 7.0]   # 3.5 is inside the refractory gap
    assert osig.events_from_windows(pos, min_run=2, refractory_s=0.0) == [1.5, 3.5, 7.0]
    assert osig.events_from_windows(pos, min_run=4, refractory_s=0.0) == []
    assert osig.events_from_windows(pos, min_run=2, refractory_s=0.0, latency_s=0.5)[0] == 2.0


def test_window_and_event_counts_and_summary():
    lab = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    pred = np.array([1, 0, 1, 0, 1, 0, 0, 0], dtype=bool)
    c = oe.window_counts(pred, lab)
    assert (c["tp"], c["fp"], c["fn"], c["n"]) == (2, 1, 1, 8)
    c.update(oe.event_counts([10.2, 50.0], [10.0, 30.0], 100.0))
    assert (c["ev_hit"], c["fires_good"], c["fires"], c["ev"]) == (1, 1, 2, 2)
    assert 0.0 < c["ev_hit_chance"] < 0.5            # two fires rarely land in 2 x 3.5 s of a 100 s file
    s = oe.summarize([c])
    assert s["w_precision"] == pytest.approx(2 / 3)
    assert s["w_recall"] == pytest.approx(2 / 3)
    assert s["w_prevalence"] == pytest.approx(3 / 8)
    assert s["w_chance_f1"] == pytest.approx(3 / 8)   # a coin at the same rate: P = prevalence = rate here
    assert s["e_precision"] == pytest.approx(0.5) and s["e_recall"] == pytest.approx(0.5)
    assert s["e_f1_lift"] > 0.3


def test_a_detector_that_always_says_overlap_gets_no_event_lift():
    ev = [20.0, 60.0, 100.0]
    always = list(np.arange(1.0, 120.0, 3.0))        # a fire every 3 s
    c = oe.event_counts(always, ev, 120.0)
    s = oe.prf_event(c)
    assert s["e_recall"] == 1.0
    assert abs(s["e_recall_lift"]) < 0.05 and abs(s["e_f1_lift"]) < 0.05


def test_bootstrap_resamples_recordings_and_pairs_differences():
    a = [{"tp": 8, "fp": 2, "fn": 2, "n": 100, "pos": 10, "pred": 10} for _ in range(6)]
    b = [{"tp": 4, "fp": 6, "fn": 6, "n": 100, "pos": 10, "pred": 10} for _ in range(6)]
    ci = oe.bootstrap(a, n=200)
    assert ci["w_f1"] == [0.8, 0.8]
    d = oe.bootstrap(a, b, n=200)
    assert d["w_f1"] == [0.4, 0.4]


def test_change_windows_mark_only_windows_ending_after_the_change():
    s = oe.change_windows([1.2], 8, span_s=1.0)
    # window k ends at (k+1)*0.5: the first to end at/after 1.2 is k=2 (1.5), the span covers ends < 2.2
    assert s.tolist() == [0, 0, 1, 1, 0, 0, 0, 0]


def test_trigger_fires_turn_modes_use_phone_identity_and_detected_overlap():
    rows = [
        {"start": 0.0, "end": 4.0, "fire_t": 5.0, "text": "a b c", "skip": None, "ident": "other", "shipped": []},
        {"start": 4.0, "end": 8.0, "fire_t": 9.0, "text": "a b c", "skip": None, "ident": "self", "shipped": ["heat"]},
        {"start": 8.0, "end": 12.0, "fire_t": 13.0, "text": "a b c", "skip": None, "ident": "self", "shipped": []},
    ]
    r = {"timing": {"rows": rows}}
    pred = np.zeros(24, dtype=bool)
    pred[2:5] = True       # 1.0-2.5 s: inside the other person's turn
    pred[10:13] = True     # 5.0-6.5 s: inside the wearer's first turn
    assert oe.trigger_fires(r, pred, "turn_self", min_ovl_s=1.0, gap_s=0.0) == [9.0]
    assert oe.trigger_fires(r, pred, "turn_any", min_ovl_s=1.0, gap_s=0.0) == [5.0, 9.0]
    assert oe.trigger_fires(r, pred, "turn_any", min_ovl_s=1.0, gap_s=8.0) == [5.0]
    assert oe.trigger_fires(r, None, "shipped") == [9.0]
    assert oe.trigger_fires(r, pred, "mid", min_run=2, gap_s=0.0, latency_s=0.5) == [2.5, 6.5]

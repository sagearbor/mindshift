"""The wearer-identity bench's decision rules on synthetic embeddings (no cache, no audio).

Real numbers come from ``scripts/wearer_identity_bench.py`` over the cached corpus embeddings;
these tests pin what the rules DO, so the reported comparison stays honest:
causal, the shipped accepts are never lost, and precision/recall are counted the plain way.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "wearer_identity_bench", Path(__file__).resolve().parents[1] / "scripts" / "wearer_identity_bench.py")
wb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = wb   # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(wb)

DIM = 8
P = dict(thr=0.60, pool_min=0.7, pool_sec=3.0, min_pool=2, s_floor=0.4, tau_join=0.4, rel_margin=0.15, min_judge=0.0)


def vec(c, off=1, c2=0.0, off2=2):
    """Unit vector at cosine ``c`` to the print (axis 0)."""
    v = np.zeros(DIM)
    v[0], v[off2] = c, c2
    v[off] = np.sqrt(max(0.0, 1 - c * c - c2 * c2))
    return v


def trial(rows):
    """rows: (embedding, seconds, is_wearer) in time order."""
    t, turns = 0.0, []
    for _, d, own in rows:
        turns.append({"start": t, "end": t + d, "dur": d, "overlap": 0.0, "spk": "W" if own else "O"})
        t += d + 0.2
    pr = np.zeros(DIM)
    pr[0] = 1.0
    return wb.Trial("syn", "SYN", "dev", "W", 0.0, t, turns, np.stack([r[0] for r in rows]),
                    np.zeros(len(rows)), np.array([r[2] for r in rows]), pr)


def test_shipped_rule_is_a_plain_threshold():
    tr = trial([(vec(0.61), 3, True), (vec(0.59), 3, True), (vec(0.2), 3, False)])
    assert wb.shipped(tr).tolist() == [True, False, False]


def test_relative_match_recovers_a_sub_bar_wearer_turn_once_the_session_print_exists():
    in_room = vec(0.75)
    rows = [(in_room, 4, True), (in_room, 4, True), (vec(0.1, off=3), 4, False), (vec(0.45), 4, True)]
    pred, via = wb.rule_b(trial(rows), P)
    assert pred.tolist() == [True, True, False, True]
    assert via.tolist() == [1, 1, 0, 2]          # the last one came from the session print, not the bar


def test_relative_match_is_causal():
    """The same sub-bar turn BEFORE the session print exists is not accepted."""
    in_room = vec(0.75)
    rows = [(vec(0.45), 4, True), (in_room, 4, True), (in_room, 4, True)]
    pred, _ = wb.rule_b(trial(rows), P)
    assert pred.tolist() == [False, True, True]


def test_relative_match_rejects_a_turn_nearer_another_session_voice():
    in_room = vec(0.75)
    other = vec(0.3)              # same room direction: close to the session print as well
    ambiguous = vec(0.45)         # 0.93 to the session print but 0.99 to the other voice
    rows = [(in_room, 4, True), (in_room, 4, True), (other, 4, False), (ambiguous, 4, False)]
    pred, _ = wb.rule_b(trial(rows), P)
    assert pred.tolist() == [True, True, False, False]
    loose = dict(P, rel_margin=-1.0)   # no margin = plain session adaptation: the false accept returns
    assert wb.rule_b(trial(rows), loose)[0].tolist() == [True, True, False, True]


def test_relative_match_never_drops_a_shipped_accept():
    rng = np.random.default_rng(0)
    rows = [(vec(float(c), off=int(o)), float(d), bool(w))
            for c, o, d, w in zip(rng.uniform(0, 0.95, 60), rng.integers(1, DIM, 60), rng.uniform(0.6, 8, 60), rng.random(60) < 0.3)]
    tr = trial(rows)
    assert not (wb.shipped(tr) & ~wb.rule_b(tr, P)[0]).any()


def test_counts_and_pooled_are_turn_level_precision_and_recall():
    tr = trial([(vec(0.9), 2, True), (vec(0.9), 4, False), (vec(0.1), 6, True), (vec(0.1), 8, False)])
    c = wb.counts(tr, wb.shipped(tr))
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    m = wb.pooled([c, c])
    assert m["recall"] == pytest.approx(0.5) and m["precision"] == pytest.approx(0.5) and m["false_self"] == pytest.approx(0.5)
    assert m["recall_sec"] == pytest.approx(2 / 8)            # seconds-weighted: 2 s found of 8 s spoken


def test_features_are_causal():
    """Changing a LATER turn must not change an earlier turn's features."""
    rows = [(vec(0.8), 4, True), (vec(0.2, off=3), 4, False), (vec(0.5), 4, True), (vec(0.7), 4, True)]
    a = wb.features(trial(rows))
    rows[3] = (vec(0.05, off=4), 9, False)
    b = wb.features(trial(rows))
    assert np.allclose(a[:3], b[:3])

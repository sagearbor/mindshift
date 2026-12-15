"""Pure-math tests for the emotion late-fusion helpers (no weights, no network)."""
import numpy as np
import pytest

from eval.emotion_fusion.fusion import LABELS, decide, fuse, temperature_scale


def test_labels_match_the_acoustic_model_contract():
    assert LABELS == ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]


def test_temperature_one_is_identity_and_higher_flattens():
    p = np.array([0.7, 0.1, 0.05, 0.05, 0.05, 0.05])
    assert np.allclose(temperature_scale(p, 1.0), p)
    flat = temperature_scale(p, 2.0)
    assert flat.sum() == pytest.approx(1.0)
    assert flat.max() < p.max()
    assert flat.argmax() == p.argmax()  # calibration never changes the top label


def test_temperature_handles_zero_probabilities_and_batches():
    p = np.array([[1.0, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0]])
    out = temperature_scale(p, 1.5)
    assert out.shape == p.shape
    assert np.isfinite(out).all()
    assert np.allclose(out.sum(axis=1), 1.0)


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        temperature_scale(np.full(6, 1 / 6), 0.0)


def test_fuse_weight_endpoints_and_midpoint():
    a = np.array([0.6, 0.0, 0.0, 0.0, 0.4, 0.0])
    t = np.array([0.0, 0.0, 0.0, 0.2, 0.8, 0.0])
    assert np.allclose(fuse(a, t, weight=1.0), a)
    assert np.allclose(fuse(a, t, weight=0.0), t)
    mid = fuse(a, t, weight=0.5)
    assert np.allclose(mid, [0.3, 0, 0, 0.1, 0.6, 0])
    assert LABELS[int(mid.argmax())] == "neutral"


def test_fuse_rejects_bad_weight_and_shape():
    a = np.full(6, 1 / 6)
    with pytest.raises(ValueError):
        fuse(a, a, weight=1.5)
    with pytest.raises(ValueError):
        fuse(a, np.full(4, 0.25))


def test_decide_abstains_below_threshold():
    p = np.array([0.4, 0.0, 0.0, 0.0, 0.35, 0.25])
    assert decide(p) == {"label": "anger", "confidence": pytest.approx(0.4), "abstained": False}
    low = decide(p, abstain_below=0.5)
    assert low["abstained"] is True and low["label"] is None

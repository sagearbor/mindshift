"""Late fusion of two emotion probability vectors (acoustic model + text LLM).

Pure numpy, no weights and no I/O. Evaluation-only: the 2026-12-15 study
found that mixing the voice model into the text label did NOT help on natural speech,
so none of this is wired into the server. See the PR that added this folder.
"""
import numpy as np

LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]


def temperature_scale(probs, temperature):
    """Re-calibrate probabilities: p_T proportional to p ** (1 / T).

    T > 1 flattens (less confident), T < 1 sharpens, T == 1 is the identity.
    The top label never changes. Accepts one vector or a batch (rows).
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    p = np.asarray(probs, dtype=float)
    logp = np.log(np.clip(p, 1e-12, None)) / temperature
    logp -= logp.max(axis=-1, keepdims=True)
    out = np.exp(logp)
    return out / out.sum(axis=-1, keepdims=True)


def fuse(acoustic, text, weight=0.5, temperature=1.0):
    """weight * calibrated acoustic + (1 - weight) * text, renormalised."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    a, t = np.asarray(acoustic, dtype=float), np.asarray(text, dtype=float)
    if a.shape != t.shape or a.shape[-1] != len(LABELS):
        raise ValueError(f"expected two matching (..., {len(LABELS)}) arrays, got {a.shape} and {t.shape}")
    out = weight * temperature_scale(a, temperature) + (1.0 - weight) * t
    return out / out.sum(axis=-1, keepdims=True)


def decide(probs, abstain_below=0.0):
    """Top label, or an explicit abstention when the top probability is below the bar."""
    p = np.asarray(probs, dtype=float)
    k = int(p.argmax())
    conf = float(p[k])
    if conf < abstain_below:
        return {"label": None, "confidence": conf, "abstained": True}
    return {"label": LABELS[k], "confidence": conf, "abstained": False}

"""Scoring helpers: accuracy, macro-F1, neutral threshold, dialogue bootstrap. Pure numpy."""
import json

import numpy as np

LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]
NEU = LABELS.index("neutral")
GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]


def load_run(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def decide(probs, t=1.0):
    """Top non-neutral label when its probability >= t * P(neutral), else neutral.
    Missing probabilities (unparsed reply) count as neutral: the honest fallback."""
    if probs is None:
        return NEU
    p = np.asarray(probs, dtype=float)
    q = p.copy()
    q[NEU] = -1.0
    k = int(q.argmax())
    return k if (p[k] > 0 and p[k] >= t * p[NEU]) else NEU


def preds(rows, t=1.0):
    return np.array([decide(r["probs"], t) for r in rows])


def gold(rows):
    return np.array([LABELS.index(r["gold"]) for r in rows])


def accuracy(y, p):
    return float((y == p).mean())


def macro_f1(y, p):
    f = []
    for k in range(len(LABELS)):
        tp = ((y == k) & (p == k)).sum()
        fp = ((y != k) & (p == k)).sum()
        fn = ((y == k) & (p != k)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def recall_per_label(y, p):
    return {lab: (float(((y == k) & (p == k)).sum() / max(1, (y == k).sum())), int((y == k).sum()))
            for k, lab in enumerate(LABELS)}


def confusion(y, p):
    m = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def choose_threshold(rows, f1_floor):
    y = gold(rows)
    best = None
    for t in GRID:
        p = preds(rows, t)
        a, f = accuracy(y, p), macro_f1(y, p)
        if f >= f1_floor and (best is None or a > best[1]):
            best = (t, a, f)
    return best


def dialogue_bootstrap(dias, stat, n=2000, seed=0):
    """dias: array of dialogue ids per line. stat(idx) -> float(s). 95% percentile interval."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(dias)
    members = {d: np.flatnonzero(dias == d) for d in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[d] for d in pick])
        vals.append(stat(idx))
    vals = np.array(vals)
    return np.percentile(vals, 2.5, axis=0), np.percentile(vals, 97.5, axis=0)

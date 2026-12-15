#!/usr/bin/env python3
"""Wearer-identity decision-rule bench over cached ECAPA turn embeddings (2026-12-15).

Question: can a smarter DECISION (cluster-level voting, session-relative matching, a fused
score over causal features) find more of the wearer's turns than the shipped per-turn rule
(cosine to the enrolled print >= 0.60) without losing precision?  Answer on held-out: barely.
See docs/research/2026-12-15-wearer-identity-cluster-rules.md.

Input: the per-session caches written by the 2026-10-10 voice bench
(``tmp/recordings/fable_voice/cache/*.ecapa.npz``; override with WEARER_BENCH_CACHE). Every
ground-truth turn of AMI / CHiME-6 / SBCSAE sessions embedded the way the phone does it, plus
a 30 s enrollment print per speaker. A TRIAL = one session x one speaker taken as the wearer.
Free and offline: no audio is read, no API is called.

  uv run --no-project --python 3.12 --with numpy --with scikit-learn \
      python scripts/wearer_identity_bench.py            # DEV + one look at TEST + bootstrap

Split (by conversation): DEV = the bench's dev AMI + CHiME-6 sessions (SBCSAE is evaluation-only
and is never tuned on); TEST = the bench's held-out sessions (AMI TS*, CHiME-6 S09, even SBCSAE),
i.e. the set the "29 % of wearer turns" figure came from; the odd SBCSAE sessions are scored as a
second untouched set. Every rule is CAUSAL: a turn is judged from itself and earlier turns only.
"""

from __future__ import annotations
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np

CACHE = Path(os.getenv("WEARER_BENCH_CACHE") or "/Users/sagearbor/projects/githubs/mindshift/tmp/recordings/fable_voice/cache")
NOT_PEOPLE = {"MANY", "ENV", "AUD"}
MIN_OWN = 8


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def load(path):
    z = np.load(path, allow_pickle=False)
    d = json.loads(str(z["json"]))
    d["turn_emb"], d["loud"] = z["turn_emb"], z["loud"]
    for k in z.files:
        if k.startswith("enroll/"):
            _, spk, src = k.split("/")
            d["enroll"][spk][src] = z[k]
    return d


@dataclass
class Trial:
    session: str
    corpus: str
    split: str          # bench split: dev | held
    wearer: str
    horizon: float
    duration: float
    turns: list
    emb: np.ndarray
    loud: np.ndarray
    own: np.ndarray
    pr: np.ndarray      # 30 s mix print
    @property
    def dur(self): return np.array([t["dur"] for t in self.turns])
    @property
    def overlap(self): return np.array([t["overlap"] for t in self.turns])
    @property
    def my_split(self):
        # SBCSAE is evaluation-only: never tuned on. DEV = bench-dev AMI + CHiME-6.
        if self.split == "held": return "test"
        return "extra_sbc" if self.corpus == "SBCSAE" else "dev"


def mean_print(chunks, seconds, chunk_s):
    keep, got = [], 0.0
    for i, s in enumerate(chunk_s):
        if got >= seconds - 1e-6: break
        keep.append(i); got += s
    if not keep or got < seconds * 0.8: return None
    return unit(chunks[keep].mean(0))


def build_trials(model="ecapa"):
    out = []
    for p in sorted(CACHE.glob(f"*.{model}.npz")):
        d = load(p); m = d["meta"]; turns = d["turns"]
        for spk, e in d["enroll"].items():
            if spk in NOT_PEOPLE or e["horizon"] in (None, float("inf")) or "mix" not in e: continue
            idx = [i for i, t in enumerate(turns) if t["start"] >= e["horizon"]]
            own = np.array([turns[i]["spk"] == spk for i in idx])
            if own.sum() < MIN_OWN or (~own).sum() < MIN_OWN: continue
            pr = mean_print(e["mix"], 30.0, e["chunk_s"])
            if pr is None: continue
            out.append(Trial(m["id"], m["corpus"], m["split"], spk, e["horizon"], m["duration"],
                             [turns[i] for i in idx], d["turn_emb"][idx], d["loud"][idx], own, pr))
    return out


def shipped(tr, thr=0.60):
    return (tr.emb @ tr.pr) >= thr


def cluster_rule(tr, P):
    """Causal: each turn is judged with only itself and earlier turns.
    Returns (pred bool array, info). pred True = "that's the wearer"."""
    emb, dur, pr = tr.emb, tr.dur, tr.pr
    order = np.argsort([t["end"] for t in tr.turns], kind="stable")
    cents, secs, nturn = [], [], []
    pred = np.zeros(len(emb), bool)
    via = np.zeros(len(emb), int)   # 0 none, 1 direct, 2 cluster
    for i in order:
        e, d = emb[i], float(dur[i]); s = float(e @ pr)
        sims = np.array([float(e @ unit(c)) for c in cents]) if cents else np.zeros(0)
        k = int(sims.argmax()) if len(sims) else -1
        if d >= P["min_cluster_dur"]:
            if k >= 0 and sims[k] >= P["tau_c"]:
                cents[k] = cents[k] + e * min(d, 10.0); secs[k] += d; nturn[k] += 1
            else:
                cents.append(e * min(d, 10.0)); secs.append(d); nturn.append(1); k = len(cents) - 1
                sims = np.append(sims, 1.0)
        direct = s >= P["thr"]
        # which cluster is the wearer's right now
        elig = [c for c in range(len(cents)) if secs[c] >= P["min_secs"] and nturn[c] >= P["min_turns"]]
        selfc, S = -1, {}
        if elig:
            S = {c: float(unit(cents[c]) @ pr) for c in elig}
            rank = sorted(elig, key=lambda c: -S[c])
            b = rank[0]
            second = S[rank[1]] if len(rank) > 1 else -1.0
            if S[b] >= P["T_hi"] and S[b] - second >= P["margin"]:
                selfc = b
        viac = False
        if selfc >= 0 and k >= 0 and len(sims) > selfc:
            ss = sims[selfc] if not (k == selfc and sims[k] == 1.0) else 1.0
            others = [sims[c] for c in range(len(sims)) if c != selfc]
            rel = ss - (max(others) if others else -1.0)
            viac = (ss >= P["tau_join"] and rel >= P["rel_margin"] and s >= P["s_floor"] and d >= P["min_judge"])
        veto = False
        if direct and P.get("veto") and selfc >= 0 and k >= 0 and k != selfc and len(sims) > selfc:
            veto = (sims[k] - sims[selfc]) >= P["veto"]
        pred[i] = (direct and not veto) or viac
        via[i] = 1 if (direct and not veto) else (2 if viac else 0)
    return pred, via


def counts(tr, pred):
    own, dur = tr.own, tr.dur
    return dict(tp=int((pred & own).sum()), fn=int((~pred & own).sum()), fp=int((pred & ~own).sum()),
                tn=int((~pred & ~own).sum()), own_sec=float(dur[own].sum()), tp_sec=float(dur[pred & own].sum()),
                oth_sec=float(dur[~own].sum()), fp_sec=float(dur[pred & ~own].sum()))


def pooled(cs):
    k = {f: sum(c[f] for c in cs) for f in cs[0]}
    return dict(recall=k["tp"] / max(1, k["tp"] + k["fn"]), precision=k["tp"] / max(1, k["tp"] + k["fp"]),
                false_self=k["fp"] / max(1, k["fp"] + k["tn"]), recall_sec=k["tp_sec"] / max(1e-9, k["own_sec"]),
                precision_sec=k["tp_sec"] / max(1e-9, k["tp_sec"] + k["fp_sec"]), n_own=k["tp"] + k["fn"], n_other=k["fp"] + k["tn"])


def fmt(m):
    return (f"recall {m['recall']:.3f} prec {m['precision']:.3f} false-self {m['false_self']:.4f} "
            f"rec_sec {m['recall_sec']:.3f} prec_sec {m['precision_sec']:.3f} (own {m['n_own']}, other {m['n_other']})")


# ---- rule B: relative session match ------------------------------------------


def rule_b(tr, P):
    """Relative session match (what ``SpeakerLabeler`` ``sessionAdapt`` + ``otherMargin`` does).
 - direct: cos(turn, enrolled print) >= thr  -> wearer (shipped, unchanged)
 - turns the print vouched for (>= pool_min, >= pool_sec long) are pooled into a SESSION-SELF centroid
 - every unmatched turn goes through the shipped unknown clustering (0.48, >= 1.5 s to found a cluster)
 - NEW "relative session match": an unmatched turn is the wearer when
       cos(turn, session-self) >= tau_join
   AND cos(turn, session-self) - max cos(turn, any OTHER-voice cluster centroid) >= rel_margin
   AND cos(turn, enrolled print) >= s_floor      (stay tied to the enrolled voice)
   AND session-self holds >= min_pool turns
   such a turn is NOT pooled and does NOT join / found an other-voice cluster.
Causal: each turn uses only itself and earlier turns."""
    emb, dur, pr = tr.emb, tr.dur, tr.pr
    order = np.argsort([t["end"] for t in tr.turns], kind="stable")
    n = len(emb)
    pred = np.zeros(n, bool); via = np.zeros(n, int)
    selfsum = None; selfn = 0
    cents = []; cnt = []
    for i in order:
        e, d = emb[i], float(dur[i]); s = float(e @ pr)
        if s >= P["thr"]:
            pred[i] = True; via[i] = 1
            if s >= P["pool_min"] and d >= P["pool_sec"]:
                selfsum = e.copy() if selfsum is None else selfsum + e; selfn += 1
            continue
        sims = np.array([float(e @ c) for c in cents]) if cents else np.zeros(0)
        om = float(sims.max()) if len(sims) else -1.0
        if selfn >= P["min_pool"] and s >= P["s_floor"] and d >= P.get("min_judge", 0.0):
            ss = float(e @ unit(selfsum))
            if ss >= P["tau_join"] and ss - om >= P["rel_margin"]:
                pred[i] = True; via[i] = 2
                continue
        # shipped unknown clustering (running mean of unit vectors, renormalised)
        if len(sims) and om >= 0.48:
            k = int(sims.argmax()); c = cents[k] * cnt[k] + e; cnt[k] += 1; cents[k] = unit(c)
        elif d >= 1.5:
            cents.append(e.copy()); cnt.append(1)
    return pred, via


# ---- fused score: causal per-turn features ------------------------------------


NAMES = ["s", "logdur", "ss", "om", "rel", "s_minus_med", "gap_self", "prev_s", "has_self", "loud_z"]

def features(tr):
    emb, dur, pr = tr.emb, tr.dur, tr.pr
    order = np.argsort([t["end"] for t in tr.turns], kind="stable")
    n = len(emb); F = np.zeros((n, len(NAMES)))
    selfsum = None; selfn = 0; cents = []; cnt = []; hist = []; last_self_end = None; prev_s = 0.0; louds = []
    for i in order:
        e, d = emb[i], float(dur[i]); s = float(e @ pr); t = tr.turns[i]
        sims = np.array([float(e @ c) for c in cents]) if cents else np.zeros(0)
        om = float(sims.max()) if len(sims) else 0.0
        ss = float(e @ unit(selfsum)) if selfn >= 2 else 0.0
        med = float(np.median(hist)) if len(hist) >= 5 else 0.15
        gap = min(30.0, t["start"] - last_self_end) if last_self_end is not None else 30.0
        lz = (float(tr.loud[i]) - np.mean(louds)) / (np.std(louds) + 1.0) if len(louds) >= 5 else 0.0
        F[i] = [s, np.log(max(d, 0.3)), ss, om, (ss - om) if selfn >= 2 else 0.0, s - med, max(gap, -5.0), prev_s, float(selfn >= 2), lz]
        hist.append(s); prev_s = s; louds.append(float(tr.loud[i]))
        if s >= 0.60:
            last_self_end = t["end"]
            if d >= 1.5:
                selfsum = e.copy() if selfsum is None else selfsum + e; selfn += 1
        elif len(sims) and om >= 0.48:
            k = int(sims.argmax()); c = cents[k] * cnt[k] + e; cnt[k] += 1; cents[k] = unit(c)
        elif d >= 1.5:
            cents.append(e.copy()); cnt.append(1)
    return F


def main(out_path="wearer_identity_bench.json"):
    """Frozen candidates (chosen on DEV), scored on DEV, TEST (one look) and the odd SBCSAE sessions,
    with a 2000-draw bootstrap over conversations."""
    warnings.filterwarnings("ignore")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    ALL = build_trials()
    DEV = [t for t in ALL if t.my_split == "dev"]
    B_FS = dict(thr=0.60, pool_min=0.7, pool_sec=3.0, min_pool=2, s_floor=0.4, tau_join=0.4, rel_margin=0.15, min_judge=0.0)
    B_SAFE = dict(thr=0.60, pool_min=0.65, pool_sec=3.0, min_pool=2, s_floor=0.25, tau_join=0.4, rel_margin=0.3, min_judge=1.5)
    # fused GBM: fit on DEV, threshold on DEV = highest recall with precision >= shipped DEV precision (in-sample; frozen before TEST)
    cols = list(range(len(NAMES) - 1))
    Xd = np.concatenate([features(t) for t in DEV])[:, cols]; yd = np.concatenate([t.own for t in DEV])
    gbm = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0).fit(Xd, yd)
    # threshold from session-grouped CV predictions on DEV (not in-sample)
    gd = np.concatenate([[t.session] * len(t.own) for t in DEV]); p = np.zeros(len(yd))
    for a, b in GroupKFold(n_splits=5).split(Xd, yd, gd):
        p[b] = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0).fit(Xd[a], yd[a]).predict_proba(Xd[b])[:, 1]
    sd = Xd[:, 0]; base_prec = (yd & (sd >= .6)).sum() / (sd >= .6).sum()
    o = np.argsort(-p); tp = np.cumsum(yd[o]); prec = tp / np.arange(1, len(p) + 1); j = np.where(prec >= base_prec)[0][-1]; GBM_THR = float(p[o][j])
    print("GBM threshold frozen on DEV:", round(GBM_THR, 4), "DEV-CV recall", round(float(tp[j] / yd.sum()), 3))
    METHODS = {
        "shipped (cos>=0.60)": lambda t: shipped(t),
        "bar 0.57": lambda t: shipped(t, 0.57),
        "relative session match (fs<=2.5% config)": lambda t: rule_b(t, B_FS)[0],
        "relative session match (precision-safe config)": lambda t: rule_b(t, B_SAFE)[0],
        "fused GBM (9 causal features)": lambda t: gbm.predict_proba(features(t)[:, cols])[:, 1] >= GBM_THR,
    }
    out = {}
    rng = np.random.default_rng(20261215)
    for split in ("dev", "test", "extra_sbc"):
        T = [t for t in ALL if t.my_split == split]
        sessions = sorted({t.session for t in T})
        C = {m: [counts(t, f(t)) for t in T] for m, f in METHODS.items()}
        bysess = {s: [i for i, t in enumerate(T) if t.session == s] for s in sessions}
        boots = [np.concatenate([bysess[s] for s in rng.choice(sessions, len(sessions))]) for _ in range(2000)]
        out[split] = {"n_sessions": len(sessions), "n_trials": len(T), "methods": {}}
        print(f"\n== {split}: {len(sessions)} conversations, {len(T)} wearer trials")
        base = C["shipped (cos>=0.60)"]
        for m in METHODS:
            pm = pooled(C[m]); bs = [pooled([C[m][i] for i in b]) for b in boots]; bb = [pooled([base[i] for i in b]) for b in boots]
            ci = lambda k: [float(np.percentile([x[k] for x in bs], q)) for q in (2.5, 97.5)]
            dci = lambda k: [float(np.percentile([x[k] - y[k] for x, y in zip(bs, bb)], q)) for q in (2.5, 97.5)]
            per_corpus = {c: pooled([C[m][i] for i, t in enumerate(T) if t.corpus == c]) for c in sorted({t.corpus for t in T})}
            per_sess = {s: pooled([C[m][i] for i in bysess[s]]) for s in sessions}
            out[split]["methods"][m] = {"pooled": pm, "ci": {k: ci(k) for k in ("recall", "precision", "false_self", "recall_sec")},
                                        "delta_ci": {k: dci(k) for k in ("recall", "precision", "false_self", "recall_sec")},
                                        "per_corpus": per_corpus, "per_session": per_sess}
            print(f"{m:48s} recall {pm['recall']:.3f} [{ci('recall')[0]:.3f},{ci('recall')[1]:.3f}] prec {pm['precision']:.3f} [{ci('precision')[0]:.3f},{ci('precision')[1]:.3f}] "
                  f"fs {pm['false_self']:.4f} rec_sec {pm['recall_sec']:.3f} | d_recall [{dci('recall')[0]:+.3f},{dci('recall')[1]:+.3f}] d_prec [{dci('precision')[0]:+.3f},{dci('precision')[1]:+.3f}]")
            for c, v in per_corpus.items(): print(f"      {c:8s} recall {v['recall']:.3f} prec {v['precision']:.3f} fs {v['false_self']:.4f} rec_sec {v['recall_sec']:.3f}")
    json.dump({"configs": {"B_FS": B_FS, "B_SAFE": B_SAFE, "GBM_THR": GBM_THR, "gbm_features": [NAMES[c] for c in cols]}, "results": out}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:2])

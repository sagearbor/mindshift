"""Late-fusion evaluation: tune on CREMA-D DEV, score each TEST set once.

Reads the per-clip outputs written by run_acoustic / run_odyssey / run_text_llm
(under <work>/preds and <work>/text) and the private CREMA-D manifest + cached
DEV/TEST probabilities. Writes <work>/analysis.json. See <work>/PREREG.md.

usage: MINDSHIFT_EMOTION_PRIVATE=... python -m eval.emotion_fusion.analyze <work_dir>
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from eval.emotion_fusion.fusion import LABELS, fuse, temperature_scale

NEU = LABELS.index("neutral")
RNG = np.random.default_rng(20261215)
N_BOOT = 2000


# ---------------------------------------------------------------- metrics
def acc(y, pred):
    return float((y == pred).mean())


def macro_f1(y, pred):
    f = []
    for k in range(len(LABELS)):
        tp = ((pred == k) & (y == k)).sum()
        fp = ((pred == k) & (y != k)).sum()
        fn = ((pred != k) & (y == k)).sum()
        if tp + fp + fn == 0:
            continue  # class absent from both truth and prediction
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def confusion(y, pred):
    m = np.zeros((6, 6), int)
    for a, b in zip(y, pred):
        m[a, b] += 1
    return m.tolist()


def boot(y, pred, idx):
    a = [acc(y[i], pred[i]) for i in idx]
    f = [macro_f1(y[i], pred[i]) for i in idx]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))], \
           [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]


def paired(y, p1, p2, idx):
    d = [acc(y[i], p1[i]) - acc(y[i], p2[i]) for i in idx]
    return {"diff": acc(y, p1) - acc(y, p2), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())


def ece(y, p, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


# ---------------------------------------------------------------- systems
def disagree_neutral(pa, pt):
    a, t = pa.argmax(1), pt.argmax(1)
    return np.where(a == t, a, NEU)


def abstain_pred(p, tau):
    pred = p.argmax(1)
    ab = p.max(1) < tau
    return np.where(ab, NEU, pred), ab


def score(name, y, pred, idx, extra=None):
    ci_a, ci_f = boot(y, pred, idx)
    row = {"system": name, "n": int(len(y)), "accuracy": acc(y, pred), "acc_ci": ci_a,
           "macro_f1": macro_f1(y, pred), "f1_ci": ci_f, "confusion": confusion(y, pred)}
    row.update(extra or {})
    return row


def evaluate(tag, y, pa_small, pa_tiny, pt, cfg, out, pt45=None, m45=None, ody=None, mody=None):
    """Score every pre-registered system on one TEST set."""
    n = len(y)
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    T, w_dev, tau = cfg["T"], cfg["w_dev"], cfg["tau"]
    pa = temperature_scale(pa_small, T)
    f1 = fuse(pa_small, pt, weight=w_dev, temperature=T)
    f2 = fuse(pa_small, pt, weight=0.5, temperature=T)
    f4, ab = abstain_pred(f2, tau)
    preds = {
        "S0 always-neutral": np.full(n, NEU),
        "S1 acoustic SMALL": pa_small.argmax(1),
        "S1t acoustic TINY": pa_tiny.argmax(1),
        "S2 text haiku-5-5": pt.argmax(1),
        f"F1 avg fusion w={w_dev:g} (DEV-tuned)": f1.argmax(1),
        "F2 avg fusion w=0.5": f2.argmax(1),
        "F3 disagree->neutral": disagree_neutral(pa_small, pt),
        f"F4 F2 + abstain<{tau:g}": f4,
    }
    rows = []
    for name, pred in preds.items():
        extra = {}
        if name.startswith("F3"):
            extra["abstain_rate"] = float((pa_small.argmax(1) != pt.argmax(1)).mean())
        if name.startswith("F4"):
            extra["abstain_rate"] = float(ab.mean())
        rows.append(score(name, y, pred, idx, extra))
    res = {"n": n, "class_counts": np.bincount(y, minlength=6).tolist(), "rows": rows,
           "paired": {
               "F2 - S1": paired(y, preds["F2 avg fusion w=0.5"], preds["S1 acoustic SMALL"], idx),
               "F2 - S2": paired(y, preds["F2 avg fusion w=0.5"], preds["S2 text haiku-5-5"], idx),
               "F4 - S2": paired(y, f4, preds["S2 text haiku-5-5"], idx),
               "S2 - S1": paired(y, preds["S2 text haiku-5-5"], preds["S1 acoustic SMALL"], idx),
               "S1 - S0": paired(y, preds["S1 acoustic SMALL"], preds["S0 always-neutral"], idx),
               "S2 - S0": paired(y, preds["S2 text haiku-5-5"], preds["S0 always-neutral"], idx),
               "F2 - S0": paired(y, preds["F2 avg fusion w=0.5"], preds["S0 always-neutral"], idx),
           },
           "calibration": {"T": T, "nll_raw": nll(y, pa_small), "nll_T": nll(y, pa),
                           "ece_raw": ece(y, pa_small), "ece_T": ece(y, pa)},
           "subsets": {}}
    for label, probs, mask in (("S2b text haiku-4-5", pt45, m45), ("S3 odyssey_dim mapped", ody, mody)):
        if probs is None or mask is None or not mask.any():
            continue
        ys = y[mask]
        sidx = RNG.integers(0, len(ys), size=(N_BOOT, len(ys)))
        sub = [score(label, ys, probs[mask].argmax(1), sidx)]
        for name in ("S0 always-neutral", "S1 acoustic SMALL", "S2 text haiku-5-5", "F2 avg fusion w=0.5"):
            sub.append(score(name + " (same subset)", ys, preds[name][mask], sidx))
        res["subsets"][label] = sub
    out[tag] = res
    return preds


# ---------------------------------------------------------------- loading
def text_table(path):
    t = {}
    for line in open(path):
        r = json.loads(line)
        if r["probs"] is not None:
            t[r["id"]] = np.array(r["probs"])
    return t


def align(ids, table, fill=None):
    """Rows for ids from {id: vector}; mask marks ids that were present."""
    mask = np.array([i in table for i in ids])
    dim = len(next(iter(table.values())))
    arr = np.array([table.get(i, np.full(dim, np.nan) if fill is None else fill) for i in ids], dtype=float)
    return arr, mask


def npz_table(path, key="probs"):
    if not Path(path).exists():
        return {}
    z = np.load(path)
    return dict(zip(z["ids"].tolist(), z[key]))


def main():
    work = Path(sys.argv[1])
    priv = Path(os.environ["MINDSHIFT_EMOTION_PRIVATE"])
    out = {"labels": LABELS}
    man = json.loads((priv / "data/manifest-v2.json").read_text())
    rows = {r["id"]: r for r in man["rows"]}

    def single(r):
        return sum(1 for v in r["votes"] if v == max(r["votes"])) == 1

    fixed55, fixed45 = text_table(work / "text/fixed-h55.jsonl"), text_table(work / "text/fixed-h45.jsonl")
    out["fixed_sentence_text"] = {s: {"haiku-5-5": LABELS[int(p.argmax())], "probs": [round(float(x), 3) for x in p]}
                                  for s, p in fixed55.items()}

    # ---------------- DEV (CREMA-D dev): tune T, w, tau
    zs = np.load(priv / "results/small-finetuned-v1/export/dev_predictions.npz")
    ids = [i for i in zs["ids"].tolist() if single(rows[i])]
    pos = {i: k for k, i in enumerate(zs["ids"].tolist())}
    pa = np.array([zs["int8"][pos[i]] for i in ids], dtype=float)
    y = np.array([rows[i]["majority"] for i in ids])
    pt = np.array([fixed55[rows[i]["transcript"]] for i in ids])
    Ts = np.round(np.arange(0.5, 3.01, 0.05), 2)
    T = float(Ts[int(np.argmin([nll(y, temperature_scale(pa, t)) for t in Ts]))])
    ws = np.round(np.arange(0, 1.01, 0.1), 1)
    dev_w = {float(w): acc(y, fuse(pa, pt, weight=float(w), temperature=T).argmax(1)) for w in ws}
    w_dev = float(max(dev_w, key=lambda k: (dev_w[k], k)))
    f2 = fuse(pa, pt, weight=0.5, temperature=T)
    taus = np.round(np.arange(0.0, 0.96, 0.05), 2)
    dev_tau = {float(t): acc(y, abstain_pred(f2, t)[0]) for t in taus}
    tau = float(max(dev_tau, key=lambda k: (dev_tau[k], -k)))
    cfg = {"T": T, "w_dev": w_dev, "tau": tau}
    out["dev"] = {
        "set": "CREMA-D dev", "n": len(y), **cfg,
        "always_neutral": acc(y, np.full(len(y), NEU)),
        "acoustic_small": {"accuracy": acc(y, pa.argmax(1)), "macro_f1": macro_f1(y, pa.argmax(1)),
                           "nll_raw": nll(y, pa), "nll_T": nll(y, temperature_scale(pa, T)),
                           "ece_raw": ece(y, pa), "ece_T": ece(y, temperature_scale(pa, T))},
        "text_haiku55": {"accuracy": acc(y, pt.argmax(1)), "macro_f1": macro_f1(y, pt.argmax(1))},
        "fusion_w_sweep": dev_w, "abstain_tau_sweep": dev_tau,
        "F2_w0.5": acc(y, f2.argmax(1)),
        "F3_disagree_neutral": acc(y, disagree_neutral(pa, pt)),
        "F4": {"accuracy": dev_tau[tau], "abstain_rate": float(abstain_pred(f2, tau)[1].mean())},
    }

    # ---------------- odyssey map: dims -> 6 classes, fit on CREMA-D TRAIN only
    ody_map = None
    fit = npz_table(work / "preds/cremad_fit-odyssey.npz", "dims")
    if fit:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        fid = list(fit)
        ody_map = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(
            np.array([fit[i] for i in fid]), np.array([rows[i]["majority"] for i in fid]))
        out["odyssey_map"] = {"fit_on": "CREMA-D train", "n_fit": len(fid)}

    def ody_probs(ids, path):
        tab = npz_table(path, "dims")
        if ody_map is None or not tab:
            return None, None
        mask = np.array([i in tab for i in ids])
        p = np.full((len(ids), 6), 1 / 6)
        if mask.any():
            pp = ody_map.predict_proba(np.array([tab[i] for i in np.array(ids)[mask]]))
            full = np.zeros((mask.sum(), 6))
            full[:, ody_map.classes_] = pp
            p[mask] = full
        return p, mask

    # ---------------- TEST 1: CREMA-D test (in-domain, acted)
    zt = np.load(priv / "results/small-finetuned-v1/test-predictions.npz")
    zy = np.load(priv / "results/tiny-finetuned-v1/test-predictions.npz")
    ids = [i for i in zt["ids"].tolist() if single(rows[i])]
    pos, posy = {i: k for k, i in enumerate(zt["ids"].tolist())}, {i: k for k, i in enumerate(zy["ids"].tolist())}
    pa = np.array([zt["int8"][pos[i]] for i in ids], dtype=float)
    py = np.array([zy["int8"][posy[i]] for i in ids], dtype=float)
    y = np.array([rows[i]["majority"] for i in ids])
    pt = np.array([fixed55[rows[i]["transcript"]] for i in ids])
    p45 = np.array([fixed45[rows[i]["transcript"]] for i in ids])
    op, om = ody_probs(ids, work / "preds/cremad_test400-odyssey.npz")
    evaluate("cremad_test", y, pa, py, pt, cfg, out, p45, np.ones(len(ids), bool), op, om)
    rerun = npz_table(work / "preds/cremad_test-small.npz")
    if rerun:  # parity of this lane's audio frontend vs the cached private predictions
        common = [i for i in ids if i in rerun]
        d = np.abs(np.array([rerun[i] for i in common]) - np.array([zt["int8"][pos[i]] for i in common]))
        agree = np.mean([int(np.argmax(rerun[i]) == np.argmax(zt["int8"][pos[i]])) for i in common])
        out["frontend_parity"] = {"n": len(common), "max_abs_prob_diff": float(d.max()), "argmax_agreement": float(agree)}

    # ---------------- TEST 2: RAVDESS (cross-corpus, acted)
    code = {"01": "neutral", "03": "happiness", "04": "sadness", "05": "anger", "06": "fear", "07": "disgust"}
    sent = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}
    rs, ry = npz_table(work / "preds/ravdess-small.npz"), npz_table(work / "preds/ravdess-tiny.npz")
    ids = [i for i in rs if i.split("-")[2] in code and i in ry]
    if ids:
        y = np.array([LABELS.index(code[i.split("-")[2]]) for i in ids])
        pa, py = np.array([rs[i] for i in ids], float), np.array([ry[i] for i in ids], float)
        pt = np.array([fixed55[sent[i.split("-")[4]]] for i in ids])
        p45 = np.array([fixed45[sent[i.split("-")[4]]] for i in ids])
        op, om = ody_probs(ids, work / "preds/ravdess480-odyssey.npz")
        evaluate("ravdess", y, pa, py, pt, cfg, out, p45, np.ones(len(ids), bool), op, om)

    # ---------------- TEST 3 (primary): MELD test, natural-ish speech
    mmap = {"anger": "anger", "disgust": "disgust", "fear": "fear", "joy": "happiness",
            "neutral": "neutral", "sadness": "sadness"}
    meld = {}
    for r in csv.DictReader(open(work / "data/meld/test.csv")):
        if r["Emotion"] in mmap:
            meld[f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}"] = (LABELS.index(mmap[r["Emotion"]]), r["Dialogue_ID"])
    ms, my = npz_table(work / "preds/meld-small.npz"), npz_table(work / "preds/meld-tiny.npz")
    t55, t45 = text_table(work / "text/meld-h55.jsonl"), text_table(work / "text/meld-h45.jsonl")
    have = [i for i in meld if i in ms and i in my and i in t55]
    out["meld_coverage"] = {"labelled_non_surprise": len(meld), "with_all_systems": len(have)}

    def probe(i):
        return int(hashlib.sha256(("meld-probe:" + meld[i][1]).encode()).hexdigest(), 16) % 10 < 3

    for tag, ids in (("meld_test", [i for i in have if not probe(i)]), ("meld_probe", [i for i in have if probe(i)])):
        if not ids:
            continue
        y = np.array([meld[i][0] for i in ids])
        pa, py = np.array([ms[i] for i in ids], float), np.array([my[i] for i in ids], float)
        pt = np.array([t55[i] for i in ids])
        if tag == "meld_probe":  # diagnostics only: nothing is selected from this
            out[tag] = {"n": len(ids), "w_sweep_accuracy": {
                float(w): acc(y, fuse(pa, pt, weight=float(w), temperature=T).argmax(1)) for w in ws}}
            continue
        p45, m45 = align(ids, t45, fill=np.full(6, 1 / 6))
        op, om = ody_probs(ids, work / "preds/meld_ody-odyssey.npz")
        preds = evaluate(tag, y, pa, py, pt, cfg, out, p45, m45, op, om)
        # where does the voice help or hurt the text? (per true class recall)
        out[tag]["recall_by_class"] = {
            name: [float((preds[name][y == k] == k).mean()) if (y == k).any() else None for k in range(6)]
            for name in ("S1 acoustic SMALL", "S2 text haiku-5-5", "F2 avg fusion w=0.5")}
        out[tag]["acoustic_pred_distribution"] = np.bincount(preds["S1 acoustic SMALL"], minlength=6).tolist()

    (work / "analysis.json").write_text(json.dumps(out, indent=1))
    for tag in ("cremad_test", "ravdess", "meld_test"):
        if tag in out:
            print("==", tag, out[tag]["n"])
            for r in out[tag]["rows"]:
                print(f"  {r['system']:38s} acc {r['accuracy']:.3f} [{r['acc_ci'][0]:.3f},{r['acc_ci'][1]:.3f}]"
                      f"  F1 {r['macro_f1']:.3f}" + (f"  abstain {r['abstain_rate']:.2f}" if "abstain_rate" in r else ""))
            for s in out[tag]["subsets"].values():
                for r in s:
                    print(f"   sub {r['system']:42s} n={r['n']} acc {r['accuracy']:.3f}  F1 {r['macro_f1']:.3f}")
            print("  paired", {k: (round(v['diff'], 3), [round(c, 3) for c in v['ci']]) for k, v in out[tag]["paired"].items()})
    print("dev", json.dumps({k: v for k, v in out["dev"].items() if k not in ("fusion_w_sweep", "abstain_tau_sweep")}))


if __name__ == "__main__":
    main()

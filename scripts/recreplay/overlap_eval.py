#!/usr/bin/env python3
"""overlap_eval.py - can a single mixed channel tell "two people are talking at
once", and does that make the wearer's talk-over moments detectable?

    python scripts/recreplay/overlap_eval.py build --main <MAIN> --out <dir>
    python scripts/recreplay/overlap_eval.py feats --out <dir>            # audio frame features (cached)
    python scripts/recreplay/overlap_eval.py pyannote --out <dir> ...     # optional model scores (cached)
    python scripts/recreplay/overlap_eval.py pyannote-stride --out <dir>  # the phone probe's cheap read-out
    python scripts/recreplay/overlap_eval.py dev   --out <dir>
    python scripts/recreplay/overlap_eval.py test  --out <dir>            # ONCE, after PREREG.md

Truth (corpus human transcripts, no hand labelling here):
  AMI      word times per speaker (words within 0.3 s joined)      CC BY 4.0
  CHiME-6  utterance times per speaker                              CHiME-6 licence, research
  SBCSAE   intonation-unit times per speaker                        CC BY-ND, EVALUATION ONLY
  CONFER   no speaker truth (heat ratings only): moment metric only, EVALUATION ONLY

Tasks:
  window  each 0.5 s window is "overlap" when >= 0.25 s of it has 2+ voices.
  event   "talk-over started": a speaker starts a >= 1.5 s stretch while someone
          else still has >= 1 s to go; a fire counts in [start - 0.5 s, start + 3 s].
  moment  the timing lane's metric (scripts/recreplay/timing_eval.py), the wearer's
          rule-derived moments, lift over the same fire train circularly shifted.

Split (by recording, same as the timing lane where recordings coincide):
  DEV   = 10 full AMI meetings (not ES2003a / TS3006a) for fitting audio models,
          and the timing lane's DEV items ami_TS3004a, ami_TS3005a, chime6_S02_t7170
          for thresholds and transcript detectors.
  TEST  = the timing lane's held-out items. Window / event scores use the 9 with
          human speaker truth; the moment metric uses all 19.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "server"))

from recreplay import overlap_signals as osig  # noqa: E402
from recreplay import score as score_mod  # noqa: E402

AMI_TEST_MEETINGS = ("ES2003a", "TS3006a")
EVAL_ONLY = ("confer_", "sbcsae_")
WORD_JOIN_S = 0.3
SEED = 20261215
N_BOOT = 4000


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def ami_word_runs(ann: Path, meeting: str) -> dict[str, list]:
    out: dict[str, list] = {}
    for wf in sorted((ann / "words").glob(f"{meeting}.*.words.xml")):
        agent = wf.name.split(".")[1]
        root = ET.fromstring(wf.read_bytes())
        iv = []
        for el in root:
            if el.tag.split("}")[-1] != "w" or el.get("punc") == "true":
                continue
            st, en = el.get("starttime"), el.get("endtime")
            if st and en and float(en) > float(st):
                iv.append((float(st), float(en)))
        out[agent] = osig.merge_intervals(iv, WORD_JOIN_S)
    return out


def _clip(speakers: dict[str, list], a: float, b: float) -> dict[str, list]:
    return {k: [[max(a, x) - a, min(b, y) - a] for x, y in iv if y > a and x < b] for k, iv in speakers.items()}


def _wav_dur(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def build(main: Path, out: Path) -> None:
    from recreplay import timing_eval as te

    rec = main / "tmp" / "recordings"
    ann = main / "tmp" / "corpora" / "ami_annotations"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "turns.json").exists():
        te.build(rec, out)
    timing = {i["name"]: i for i in json.loads((out / "turns.json").read_text())["items"]}
    recs = []
    manifest = json.loads((main / "tmp" / "ami-corpus" / "manifest.json").read_text())
    for m in manifest["meetings"]:
        name = m["meeting"]
        wav = main / "tmp" / "ami-corpus" / m["mix"]
        recs.append({"name": f"amifull_{name}", "kind": "full", "corpus": "ami",
                     "split": "test_full" if name in AMI_TEST_MEETINGS else "dev_full",
                     "audio": str(wav), "dur": _wav_dur(wav), "speakers": ami_word_runs(ann, name),
                     "truth": "ami-words"})
    for name, it in sorted(timing.items()):
        if it["split"] not in ("dev", "test", "extra") or name.startswith("yt_"):
            continue
        wav = rec / "work" / name / "audio16k.wav"
        bundle = json.loads((rec / "work" / name / "run.json").read_text())
        corpus_meta = json.loads((rec / "inbox" / name / f"{name}.corpus.json").read_text())
        dur = _wav_dur(wav)
        speakers, truth = None, None
        segs, src = score_mod.truth_segments(bundle)
        seg_speakers, wearer = None, None
        if src.startswith("annotation"):
            by0: dict[str, list] = {}
            for sg in segs:
                if not sg.get("is_backchannel"):
                    by0.setdefault(sg["label"], []).append([sg["start"], sg["end"]])
                if sg.get("wearer"):
                    wearer = sg["label"]
            seg_speakers = by0
        if name.startswith("ami_"):
            a, b = corpus_meta["window_s"]
            speakers, truth = _clip(ami_word_runs(ann, corpus_meta["session"]), a, b), "ami-words"
        else:
            if src.startswith("annotation"):
                by: dict[str, list] = {}
                for s in segs:
                    by.setdefault(s["label"], []).append((s["start"], s["end"]))
                speakers, truth = {k: osig.merge_intervals(v) for k, v in by.items()}, "segments"
        words = [{"start": float(w["start"]), "end": float(w["end"]), "speaker": w.get("speaker"),
                  "confidence": w.get("confidence"), "word": w.get("word", "")}
                 for w in (bundle.get("stt") or {}).get("words") or []]
        recs.append({"name": name, "kind": "item", "corpus": name.split("_")[0], "split": it["split"],
                     "audio": str(wav), "dur": dur, "speakers": speakers, "truth": truth, "words": words,
                     "seg_speakers": seg_speakers, "wearer": wearer,
                     "eval_only": name.startswith(EVAL_ONLY)})
    (out / "recs.json").write_text(json.dumps(recs))
    for r in recs:
        if r["speakers"] is None:
            print(f"{r['split']:9} {r['name']:28} {r['dur']:7.0f}s  (no speaker truth)")
            continue
        lab = osig.window_labels(r["speakers"], r["dur"])
        ev = osig.talkover_events(r["speakers"])
        print(f"{r['split']:9} {r['name']:28} {r['dur']:7.0f}s  windows {len(lab['label']):5} overlap {lab['label'].mean():.3f} "
              f"speech {(lab['speech_s'] >= 0.25).mean():.3f} events {len(ev)}")


def load_recs(out: Path) -> list[dict]:
    return json.loads((out / "recs.json").read_text())


def read_wav(path: str) -> np.ndarray:
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, path
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
    return x


def feats(out: Path, only: str | None = None) -> None:
    d = out / "feat"
    d.mkdir(exist_ok=True)
    for r in load_recs(out):
        if only and not re.search(only, r["name"]):
            continue
        p = d / f"{r['name']}.npy"
        if p.exists():
            continue
        ff = osig.frame_features(read_wav(r["audio"]))
        np.save(p, osig.audio_window_features(ff, r["dur"]))
        print("feat", r["name"], ff.shape, flush=True)


# ---------------------------------------------------------------------------
# pyannote/segmentation-3.0 (MIT), causal use: the trailing 10 s chunk every 0.5 s
# ---------------------------------------------------------------------------

def pyannote_stride_scores(out: Path, only: str | None, chunk_s: float = 5.0, stride_windows: int = 5) -> None:
    """The cheap read-out the phone probe uses: one pass per ``stride_windows``
    windows on the trailing ``chunk_s``, reading ALL of those windows from it
    (so a window is seen with 0 .. stride-1 windows of right context)."""
    import glob
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from pyannote.audio import Model

    path = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--pyannote--segmentation-3.0/snapshots/*/pytorch_model.bin"))
    if not path:
        raise SystemExit("pyannote/segmentation-3.0 is not cached locally; not downloading")
    model = Model.from_pretrained(path[0])
    model.eval()
    d = out / f"pya{chunk_s:g}s{stride_windows}"
    d.mkdir(exist_ok=True)
    chunk = int(chunk_s * 16000)
    for r in load_recs(out):
        if only and not re.search(only, r["name"]):
            continue
        p = d / f"{r['name']}.npy"
        if p.exists():
            continue
        x = read_wav(r["audio"])
        nw = int(r["dur"] // osig.WIN_S)
        res = np.zeros((nw, 2), dtype=np.float32)
        for k1 in range(stride_windows, nw + stride_windows, stride_windows):
            k1 = min(k1, nw)
            e = int(round(k1 * osig.WIN_S * 16000))
            seg = x[max(0, e - chunk):e]
            buf = np.zeros((1, 1, chunk), dtype=np.float32)
            buf[0, 0, chunk - len(seg):] = seg
            with torch.no_grad():
                y = model(torch.from_numpy(buf)).exp().numpy()[0]
            nf = y.shape[0]
            per = nf / chunk_s * osig.WIN_S
            for j in range(stride_windows):
                k = k1 - 1 - j
                if k < 0 or (k1 - stride_windows > k):
                    continue
                a, b = int(round(nf - (j + 1) * per)), int(round(nf - j * per))
                res[k, 0] = y[a:b, 4:].sum(axis=1).mean()
                res[k, 1] = 1.0 - y[a:b, 0].mean()
        np.save(p, res)
        print("pya-stride", r["name"], res.shape, flush=True)


def pyannote_scores(out: Path, only: str | None, lag_windows: tuple[int, ...] = (0, 1), chunk_s: float = 10.0) -> None:
    import glob
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # the official pyannote checkpoint (already in the local HF cache) pickles a TorchVersion object
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from pyannote.audio import Model

    path = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--pyannote--segmentation-3.0/snapshots/*/pytorch_model.bin"))
    if not path:
        raise SystemExit("pyannote/segmentation-3.0 is not cached locally; not downloading")
    model = Model.from_pretrained(path[0])
    model.eval()
    # powerset classes of segmentation-3.0: 0 none, 1-3 one speaker, 4-6 two speakers
    d = out / ("pya" if chunk_s == 10.0 else f"pya{chunk_s:g}")
    d.mkdir(exist_ok=True)
    chunk = int(chunk_s * 16000)
    for r in load_recs(out):
        if only and not re.search(only, r["name"]):
            continue
        p = d / f"{r['name']}.npy"
        if p.exists():
            continue
        x = read_wav(r["audio"])
        nw = int(r["dur"] // osig.WIN_S)
        res = np.zeros((nw, 2 * len(lag_windows)), dtype=np.float32)   # per lag: p(overlap), p(speech)
        ends = [int(round((k + 1) * osig.WIN_S * 16000)) for k in range(nw)]
        B = 32
        for s in range(0, nw, B):
            batch = np.zeros((len(ends[s:s + B]), 1, chunk), dtype=np.float32)
            for j, e in enumerate(ends[s:s + B]):
                seg = x[max(0, e - chunk):e]
                batch[j, 0, chunk - len(seg):] = seg       # left-pad: the newest audio is always at the end
            with torch.no_grad():
                y = model(torch.from_numpy(batch)).exp().numpy()   # (b, frames, 7)
            nf = y.shape[1]
            per = nf / chunk_s * osig.WIN_S                    # frames per 0.5 s
            for li, lag in enumerate(lag_windows):
                a, b = int(round(nf - (lag + 1) * per)), int(round(nf - lag * per))
                res[s:s + len(y), 2 * li] = y[:, a:b, 4:].sum(axis=2).mean(axis=1)
                res[s:s + len(y), 2 * li + 1] = 1.0 - y[:, a:b, 0].mean(axis=1)
        np.save(p, res)
        print("pya", r["name"], res.shape, flush=True)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def window_counts(pred: np.ndarray, label: np.ndarray) -> dict:
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    n = min(len(pred), len(label))
    pred, label = pred[:n], label[:n]
    return {"tp": int((pred & label).sum()), "fp": int((pred & ~label).sum()), "fn": int((~pred & label).sum()),
            "n": int(n), "pos": int(label.sum()), "pred": int(pred.sum())}


def event_counts(fires: list[float], events: list[float], dur: float, pre: float = osig.EVENT_PRE_S,
                 post: float = osig.EVENT_POST_S) -> dict:
    f = np.asarray(sorted(fires), dtype=float)
    ev = np.asarray(sorted(events), dtype=float)
    # union of the event windows, so "is this fire inside any window" is two binary searches
    lo, hi = [], []
    for e in ev:
        if lo and e - pre <= hi[-1]:
            hi[-1] = e + post
        else:
            lo.append(e - pre)
            hi.append(e + post)
    lo, hi = np.asarray(lo), np.asarray(hi)

    def inside(t: np.ndarray) -> int:
        if not len(lo) or not len(t):
            return 0
        k = np.searchsorted(lo, t, side="right") - 1
        return int(np.count_nonzero((k >= 0) & (t <= hi[np.maximum(k, 0)])))

    hit = sum(1 for e in ev if np.any((f >= e - pre) & (f <= e + post)))
    good = inside(f)
    ch = score_mod.chance_hits(list(ev), list(f), dur, pre, post) or 0.0
    # chance for precision: the same train shifted, fraction of fires landing in an event window
    cg = 0.0
    if len(f) and len(ev) and dur > 0:
        cg = sum(inside((f + dur * k / score_mod.CHANCE_SHIFTS) % dur)
                 for k in range(score_mod.CHANCE_SHIFTS)) / score_mod.CHANCE_SHIFTS
    return {"ev": int(len(ev)), "ev_hit": int(hit), "fires": int(len(f)), "fires_good": int(good),
            "ev_hit_chance": float(ch), "fires_good_chance": float(cg), "dur": float(dur)}


def prf(tp: float, n_pred: float, n_pos: float) -> dict:
    p = tp / n_pred if n_pred else None
    r = tp / n_pos if n_pos else None
    f1 = (2 * p * r / (p + r)) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"precision": p, "recall": r, "f1": f1}


def summarize(counts: list[dict]) -> dict:
    s = {k: sum(c.get(k, 0) for c in counts) for k in counts[0]}
    out: dict = {}
    if "n" in s:
        w = prf(s["tp"], s["pred"], s["pos"])
        prev = s["pos"] / s["n"] if s["n"] else None
        rate = s["pred"] / s["n"] if s["n"] else None
        # chance = a coin with the detector's own positive rate: precision = prevalence, recall = rate
        cf1 = (2 * prev * rate / (prev + rate)) if prev and rate else 0.0
        out.update({"w_precision": w["precision"], "w_recall": w["recall"], "w_f1": w["f1"], "w_prevalence": prev,
                    "w_rate": rate, "w_chance_f1": cf1, "w_f1_lift": (w["f1"] - cf1) if w["f1"] is not None else None,
                    "w_always_f1": (2 * prev / (1 + prev)) if prev else None})
    if "ev" in s:
        e = prf_event(s)
        out.update(e)
    if "moments" in s:
        m = s["moments"]
        out.update({"m_moments": m, "m_fires": s["m_fires"], "m_hit_rate": s["m_hits"] / m if m else None,
                    "m_chance": s["m_chance"] / m if m else None,
                    "m_lift": (s["m_hits"] - s["m_chance"]) / m if m else None,
                    "m_fires_h": s["m_fires"] / (s["m_dur"] / 3600.0) if s.get("m_dur") else None})
    return out


def prf_event(s: dict) -> dict:
    p = s["fires_good"] / s["fires"] if s["fires"] else None
    r = s["ev_hit"] / s["ev"] if s["ev"] else None
    f1 = (2 * p * r / (p + r)) if p and r else (0.0 if (p is not None and r is not None) else None)
    cp = s["fires_good_chance"] / s["fires"] if s["fires"] else None
    cr = s["ev_hit_chance"] / s["ev"] if s["ev"] else None
    cf1 = (2 * cp * cr / (cp + cr)) if cp and cr else (0.0 if (cp is not None and cr is not None) else None)
    return {"e_precision": p, "e_recall": r, "e_f1": f1, "e_chance_precision": cp, "e_chance_recall": cr,
            "e_chance_f1": cf1, "e_f1_lift": (f1 - cf1) if f1 is not None and cf1 is not None else None,
            "e_recall_lift": (r - cr) if r is not None and cr is not None else None,
            "e_fires_h": s["fires"] / (s["dur"] / 3600.0) if s.get("dur") else None, "e_events": s["ev"]}


def bootstrap(counts: list[dict], other: list[dict] | None = None, n: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile 95% intervals resampling RECORDINGS; with ``other`` the
    interval is for (this - other), paired by recording."""
    rng = np.random.default_rng(seed)
    k = len(counts)
    acc: dict[str, list[float]] = {}
    for _ in range(n):
        idx = rng.integers(0, k, k)
        a = summarize([counts[i] for i in idx])
        b = summarize([other[i] for i in idx]) if other is not None else None
        for key, va in a.items():
            if va is None:
                continue
            if b is not None:
                if b.get(key) is None:
                    continue
                va = va - b[key]
            acc.setdefault(key, []).append(va)
    return {key: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for key, v in acc.items() if len(v) > n * 0.5}


def moment_counts(fires: list[float], anchors: list[float], dur: float, pre: float, post: float) -> dict:
    ft = sorted(fires)
    hits = sum(1 for x in anchors if any(x - pre <= t <= x + post for t in ft))
    ch = score_mod.chance_hits(anchors, ft, dur, pre, post) or 0.0
    return {"moments": len(anchors), "m_hits": hits, "m_chance": float(ch), "m_fires": len(ft), "m_dur": dur}

# ---------------------------------------------------------------------------
# experiment: detectors -> per-window scores
# ---------------------------------------------------------------------------

DEV_ITEMS = ("ami_TS3004a", "ami_TS3005a", "chime6_S02_t7170")
LATENCY_S = {"pyannote seg-3.0 (+0.5 s)": 0.5}     # decision delay of a detector, added to its fire times
CONTROL = "no detector (every turn)"
# POST HOC (added after the pre-registered TEST run): the read-out the phone probe implements
STRIDE = "pyannote seg-3.0, 5 s context, one pass per 2.5 s"
CHG_SPAN_S = 1.0     # a transcript speaker change marks the windows ending within this long after it


def load_all(out: Path) -> dict[str, dict]:
    timing = {i["name"]: i for i in json.loads((out / "turns.json").read_text())["items"]}
    recs = {}
    for r in load_recs(out):
        nw = int(r["dur"] // osig.WIN_S)
        r["nw"] = nw
        if r["speakers"] is not None:
            r["lab"] = osig.window_labels(r["speakers"], r["dur"])["label"][:nw]
            r["events"] = osig.talkover_events(r["speakers"])
            # the replay corpus's own rule: the WEARER starts a real turn over someone (segment truth, no backchannels)
            r["wearer_events"] = (osig.talkover_events(r["seg_speakers"], only=r["wearer"], merge_s=0.0)
                                  if r.get("seg_speakers") and r.get("wearer") else [])
        fp, pp = out / "feat" / f"{r['name']}.npy", out / "pya" / f"{r['name']}.npy"
        r["X"] = np.load(fp)[:nw] if fp.exists() else None
        r["pya"] = np.load(pp)[:nw] if pp.exists() else None
        p5 = out / "pya5" / f"{r['name']}.npy"
        r["pya5"] = np.load(p5)[:nw] if p5.exists() else None
        p55 = out / "pya5s5" / f"{r['name']}.npy"
        r["pya5s5"] = np.load(p55)[:nw] if p55.exists() else None
        if r["kind"] == "item":
            r["T"] = osig.transcript_window_features(r["words"], r["dur"])[:nw]
            r["timing"] = timing[r["name"]]
        recs[r["name"]] = r
    return recs


def change_windows(times: list[float], nw: int, span_s: float = CHG_SPAN_S) -> np.ndarray:
    """1.0 for every window whose END lies in [t, t + span) of a change time."""
    s = np.zeros(nw)
    for t in times:
        a = int(np.ceil(t / osig.WIN_S - 1e-9)) - 1
        b = int(np.ceil((t + span_s) / osig.WIN_S - 1e-9)) - 1
        s[max(0, a):max(0, min(nw, b))] = 1.0
    return s


def phone_change_times(rows: list[dict], max_gap_s: float = 0.2) -> list[float]:
    out = []
    for p, q in zip(rows, rows[1:]):
        if p["speaker"] != q["speaker"] and q["start"] - p["end"] < max_gap_s:
            out.append(float(q["start"]))
    return out


def _fit(kind: str, X: np.ndarray, y: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))
    else:
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_depth=5, l2_regularization=1.0,
                                           class_weight="balanced", random_state=0)
    return m.fit(X, y)


def detector_scores(recs: dict[str, dict], *, final: bool, cache: Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    """scores[detector][recording] = per-window score. ``final`` False: DEV
    recordings are scored by cross-validation (a model never scores a
    recording, or the meeting an item was cut from, that it was fitted on).
    ``final`` True: fit on all DEV, score everything not in DEV."""
    S: dict[str, dict[str, np.ndarray]] = {}
    items = [r for r in recs.values() if r["kind"] == "item"]
    for r in items:
        S.setdefault("chg<0.2s (baseline)", {})[r["name"]] = change_windows(osig.speaker_change_times(r["words"], 0.2), r["nw"])
        S.setdefault("word intervals intersect", {})[r["name"]] = change_windows(osig.speaker_change_times(r["words"], 0.0), r["nw"])
        S.setdefault("phone turn chg<0.2s", {})[r["name"]] = change_windows(phone_change_times(r["timing"]["rows"]), r["nw"])
    for r in recs.values():
        if r["pya"] is not None:
            S.setdefault("pyannote seg-3.0", {})[r["name"]] = r["pya"][:, 0]
            # read 0.5 s later: row k+1 holds the frames of window k seen with 0.5 s of right context
            S.setdefault("pyannote seg-3.0 (+0.5 s)", {})[r["name"]] = np.append(r["pya"][1:, 2], r["pya"][-1:, 0])
        if r.get("pya5") is not None:
            S.setdefault("pyannote seg-3.0, 5 s context", {})[r["name"]] = r["pya5"][:, 0]
        if r.get("pya5s5") is not None:
            S.setdefault(STRIDE, {})[r["name"]] = r["pya5s5"][:, 0]
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=True)["scores"].item()
        S.update(z)
        return S
    fitted_from = set(S)
    full = [r for r in recs.values() if r["split"] == "dev_full" and r["X"] is not None]
    chime = recs.get("chime6_S02_t7170")
    dev_items = [recs[n] for n in DEV_ITEMS if n in recs]

    def stack(rs, key):
        return np.vstack([r[key] for r in rs]), np.concatenate([r["lab"] for r in rs])

    def half(r, key, which):
        h = r["nw"] // 2
        sl = slice(0, h) if which == 0 else slice(h, r["nw"])
        return r[key][sl], r["lab"][sl], sl

    for kind in ("lr", "gb"):
        for with_chime in (False, True):
            name = f"audio {kind}" + (" +chime" if with_chime else "")
            S[name] = {}
            if not final:
                for r in full:
                    tr = [q for q in full if q is not r]
                    X, y = stack(tr, "X")
                    if with_chime:
                        X, y = np.vstack([X, chime["X"]]), np.concatenate([y, chime["lab"]])
                    m = _fit(kind, X, y)
                    S[name][r["name"]] = m.predict_proba(r["X"])[:, 1]
                    item = "ami_" + r["name"].split("_")[1]
                    if item in recs:
                        S[name][item] = m.predict_proba(recs[item]["X"])[:, 1]
                X, y = stack(full, "X")
                if not with_chime:
                    S[name][chime["name"]] = _fit(kind, X, y).predict_proba(chime["X"])[:, 1]
                else:
                    sc = np.zeros(chime["nw"])
                    for which in (0, 1):
                        Xc, yc, _ = half(chime, "X", 1 - which)
                        m = _fit(kind, np.vstack([X, Xc]), np.concatenate([y, yc]))
                        _, _, sl = half(chime, "X", which)
                        sc[sl] = m.predict_proba(chime["X"][sl])[:, 1]
                    S[name][chime["name"]] = sc
            else:
                X, y = stack(full + ([chime] if with_chime else []), "X")
                m = _fit(kind, X, y)
                for r in recs.values():
                    if r["split"] in ("test", "test_full", "extra") and r["X"] is not None:
                        S[name][r["name"]] = m.predict_proba(r["X"])[:, 1]
    # transcript model: DEV items only (3 recordings)
    S["transcript lr"] = {}
    if not final:
        for r in dev_items:
            tr = [q for q in dev_items if q is not r]
            X, y = stack(tr, "T")
            S["transcript lr"][r["name"]] = _fit("lr", X, y).predict_proba(r["T"])[:, 1]
    else:
        X, y = stack(dev_items, "T")
        m = _fit("lr", X, y)
        for r in items:
            if r["split"] in ("test", "extra"):
                S["transcript lr"][r["name"]] = m.predict_proba(r["T"])[:, 1]
    if cache is not None:
        np.savez(cache, scores=np.array({k: v for k, v in S.items() if k not in fitted_from}, dtype=object))
    return S

FUSION = "fusion (pyannote + audio gb)"
FUSION_INPUTS = ("pyannote seg-3.0", "pyannote seg-3.0 (+0.5 s)", "audio gb +chime")
LATENCY_S[FUSION] = 0.5


def _fusion_X(S: dict, n: str) -> np.ndarray:
    cols = [np.log(np.clip(S[d][n], 1e-4, 1 - 1e-4) / (1 - np.clip(S[d][n], 1e-4, 1 - 1e-4))) for d in FUSION_INPUTS]
    return np.stack(cols, axis=1)


def add_fusion(S: dict, recs: dict, *, final: bool, out: Path) -> None:
    """A 3-input logistic regression over the two pyannote read-outs and the
    hand-made audio model, fitted on the DEV items' cross-validated scores."""
    if not all(d in S for d in FUSION_INPUTS):
        return
    dev_items = [n for n in DEV_ITEMS if all(n in S[d] for d in FUSION_INPUTS)]
    S[FUSION] = {}
    if not final:
        for n in dev_items:
            tr = [m for m in dev_items if m != n]
            mdl = _fit("lr", np.vstack([_fusion_X(S, m) for m in tr]), np.concatenate([recs[m]["lab"] for m in tr]))
            S[FUSION][n] = mdl.predict_proba(_fusion_X(S, n))[:, 1]
        return
    cv = dict(np.load(out / "scores_cv.npz", allow_pickle=True)["scores"].item())
    for d in ("pyannote seg-3.0", "pyannote seg-3.0 (+0.5 s)"):
        cv[d] = S[d]
    mdl = _fit("lr", np.vstack([_fusion_X(cv, m) for m in DEV_ITEMS]), np.concatenate([recs[m]["lab"] for m in DEV_ITEMS]))
    for n, r in recs.items():
        if r["split"] in ("test", "test_full", "extra") and all(n in S[d] for d in FUSION_INPUTS):
            S[FUSION][n] = mdl.predict_proba(_fusion_X(S, n))[:, 1]


def score_detector(recs: dict, names: list[str], sc: dict[str, np.ndarray], thr: float, min_run: int,
                   refractory_s: float = 3.0, direct_events: dict[str, list[float]] | None = None,
                   latency_s: float = 0.0) -> list[dict]:
    counts = []
    for n in names:
        r = recs[n]
        pred = sc[n] >= thr
        c = window_counts(pred, r["lab"])
        fires = direct_events[n] if direct_events is not None else osig.events_from_windows(pred, min_run=min_run, refractory_s=refractory_s, latency_s=latency_s)
        c.update(event_counts(fires, r["events"], r["dur"]))
        counts.append(c)
    return counts


def tune(recs: dict, names: list[str], sc: dict[str, np.ndarray], latency_s: float = 0.0) -> dict:
    """Threshold = best pooled window F1 on ``names``; then min_run = best pooled event F1."""
    allv = np.concatenate([sc[n] for n in names])
    grid = sorted(set(np.round(np.quantile(allv, np.linspace(0.02, 0.98, 49)), 4)))
    if len(grid) <= 2:
        grid = [0.5]
    best = max(grid, key=lambda t: summarize(score_detector(recs, names, sc, t, 2)).get("w_f1") or 0.0)
    run = max((1, 2, 3, 4), key=lambda k: summarize(score_detector(recs, names, sc, best, k, latency_s=latency_s)).get("e_f1") or 0.0)
    return {"thr": float(best), "min_run": int(run)}


def auc(sc: np.ndarray, lab: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    lab = np.asarray(lab, bool)
    if lab.all() or not lab.any():
        return None
    return float(roc_auc_score(lab, sc))


# ---------------------------------------------------------------------------
# the timing lane's moment metric with an overlap trigger
# ---------------------------------------------------------------------------

def gap_filter(ts: list[float], gap_s: float) -> list[float]:
    out: list[float] = []
    for t in sorted(ts):
        if not out or t - out[-1] >= gap_s:
            out.append(t)
    return out


def trigger_fires(r: dict, pred: np.ndarray, mode: str, *, min_run: int = 2, min_ovl_s: float = 1.0,
                  gap_s: float = 8.0, latency_s: float = 0.5) -> list[float]:
    """Fire times of an overlap trigger on one item.
    mid       fire when ``min_run`` overlap windows in a row are seen (+latency), no identity.
    turn_self at the close of a phone turn the phone attributed to the WEARER that held
              >= ``min_ovl_s`` of detected overlap (fires when the recorded coach line would land).
    turn_any  same, any speaker.
    shipped   the shipped trigger gate (timing lane's replay)."""
    rows = r["timing"]["rows"]
    if mode == "shipped":
        return sorted(x["fire_t"] for x in rows if x["shipped"])
    if mode == "mid":
        return osig.events_from_windows(pred, min_run=min_run, refractory_s=gap_s, latency_s=latency_s)
    fires = []
    for x in rows:
        if not x["text"].strip() or x.get("skip") is not None:
            continue
        if mode == "turn_self" and x["ident"] != "self":
            continue
        if mode == "turn_truthself" and x.get("truth_ident") != "self":   # DIAGNOSTIC: ground-truth identity
            continue
        a, b = int(max(0, np.floor((x["start"] - 0.5) / osig.WIN_S))), int(np.ceil(x["end"] / osig.WIN_S))
        if pred[a:b].sum() * osig.WIN_S >= min_ovl_s:
            fires.append(x["fire_t"])
    return gap_filter(fires, gap_s)


def moments_for(r: dict, fires: list[float], rule: str | None) -> dict:
    t = r["timing"]
    anchors = [a for a, ru in zip(t["anchors"], t["rules"]) if rule is None or ru == rule]
    return moment_counts(fires, anchors, t["dur"], t["pre_s"], t["window_s"])


TRIGGER_GRID = [("mid", {"min_run": k, "gap_s": g}) for k in (2, 3, 4, 6) for g in (8.0, 15.0, 30.0)] + \
               [(m, {"min_ovl_s": x, "gap_s": g}) for m in ("turn_self", "turn_any", "turn_truthself")
                for x in (0.5, 1.0, 2.0, 3.0) for g in (0.0, 8.0)]


def fmt(v, f="{:.3f}"):
    return "  -  " if v is None else f.format(v)


def print_row(name: str, s: dict, extra: str = "") -> None:
    print(f"{name:28} win P {fmt(s.get('w_precision'))} R {fmt(s.get('w_recall'))} F1 {fmt(s.get('w_f1'))} (chance {fmt(s.get('w_chance_f1'))})"
          f" | event P {fmt(s.get('e_precision'))} R {fmt(s.get('e_recall'))} F1 {fmt(s.get('e_f1'))} (chance {fmt(s.get('e_chance_f1'))})"
          f" fires/h {fmt(s.get('e_fires_h'), '{:.0f}')} {extra}")

# ---------------------------------------------------------------------------
# per-turn: does detected overlap pick out the turns that hold a real talk-over?
# ---------------------------------------------------------------------------

def turn_rows(r: dict, pred: np.ndarray) -> list[dict]:
    """One row per phone turn the coach could answer: detected overlap seconds
    in [start - 0.5 s, end], and whether a true talk-over (anyone's / the
    wearer's) starts in that span."""
    out = []
    ev, wev = np.asarray(r["events"]), np.asarray(r["wearer_events"])
    for x in r["timing"]["rows"]:
        if not x["text"].strip():
            continue
        a, b = x["start"] - 0.5, x["end"]
        i, j = int(max(0, np.floor(a / osig.WIN_S))), int(np.ceil(b / osig.WIN_S))
        out.append({"ovl_s": float(pred[i:j].sum() * osig.WIN_S), "dur": b - a, "ident": x["ident"],
                    "any": bool(np.any((ev >= a) & (ev <= b))), "wearer": bool(np.any((wev >= a) & (wev <= b)))})
    return out


def turn_counts(rows: list[dict], min_ovl_s: float, *, label: str, self_only: bool) -> dict:
    rows = [x for x in rows if not self_only or x["ident"] == "self"]
    pred = np.array([x["ovl_s"] >= min_ovl_s for x in rows], dtype=bool)
    lab = np.array([x[label] for x in rows], dtype=bool)
    return window_counts(pred, lab)


def turn_eval(recs: dict, names: list[str], sc: dict[str, np.ndarray], thr: float, min_ovl_s: float | None = None) -> dict:
    per = {n: turn_rows(recs[n], sc[n] >= thr) for n in names}
    out: dict = {}
    for key, label, self_only in (("any", "any", False), ("wearer", "wearer", True)):
        rows = [x for n in names for x in per[n] if not self_only or x["ident"] == "self"]
        lab = np.array([x[label] for x in rows], dtype=bool)
        m = min_ovl_s
        if m is None:
            m = max((0.5, 1.0, 1.5, 2.0, 3.0, 4.0), key=lambda v: summarize(
                [turn_counts(per[n], v, label=label, self_only=self_only) for n in names]).get("w_f1") or 0.0)
        counts = [turn_counts(per[n], m, label=label, self_only=self_only) for n in names]
        out[key] = {"min_ovl_s": m, "counts": counts, "summary": summarize(counts), "n_turns": len(rows),
                    "auc_ovl_s": auc(np.array([x["ovl_s"] for x in rows]), lab) if len(rows) else None,
                    "auc_duration_control": auc(np.array([x["dur"] for x in rows]), lab) if len(rows) else None,
                    "auc_ovl_frac": auc(np.array([x["ovl_s"] / max(x["dur"], 0.5) for x in rows]), lab) if len(rows) else None}
    return out


def print_turn(det: str, t: dict) -> None:
    for key in ("any", "wearer"):
        s = t[key]["summary"]
        print(f"{det:28} turns[{key:6}] n {t[key]['n_turns']:4} base {fmt(s.get('w_prevalence'))} P {fmt(s.get('w_precision'))} R {fmt(s.get('w_recall'))} "
              f"F1 {fmt(s.get('w_f1'))} (chance {fmt(s.get('w_chance_f1'))}) min_ovl {t[key]['min_ovl_s']} | AUC ovl_s {fmt(t[key]['auc_ovl_s'])} "
              f"frac {fmt(t[key]['auc_ovl_frac'])} duration-only {fmt(t[key]['auc_duration_control'])}")


def dev(out: Path) -> None:
    recs = load_all(out)
    S = detector_scores(recs, final=False, cache=out / "scores_cv.npz")
    add_fusion(S, recs, final=False, out=out)
    names = [n for n in DEV_ITEMS]
    full = [r["name"] for r in recs.values() if r["split"] == "dev_full"]
    res = {"detectors": {}, "triggers": {}}
    print(f"DEV items: {names}; prevalence {np.concatenate([recs[n]['lab'] for n in names]).mean():.3f}")
    for det, sc in S.items():
        if not all(n in sc for n in names):
            continue
        binary = det in BINARY
        lat = LATENCY_S.get(det, 0.0)
        tn = {"thr": 0.5, "min_run": 1} if binary else tune(recs, names, sc, lat)
        direct = {n: direct_events_for(det, recs[n]) for n in names} if binary else None
        c = score_detector(recs, names, sc, tn["thr"], tn["min_run"], direct_events=direct, latency_s=lat)
        s = summarize(c)
        a = auc(np.concatenate([sc[n] for n in names]), np.concatenate([recs[n]["lab"] for n in names]))
        per = {n: auc(sc[n], recs[n]["lab"]) for n in names}
        row = {"tune": tn, "dev_items": s, "auc_pooled": a, "auc_per": per}
        if all(n in sc for n in full):
            row["auc_ami_full_cv"] = float(np.mean([auc(sc[n], recs[n]["lab"]) for n in full]))
            tf = tune(recs, full, sc)
            row["ami_full_cv"] = summarize(score_detector(recs, full, sc, tf["thr"], tf["min_run"]))
            row["ami_full_tune"] = tf
        res["detectors"][det] = row
        print_row(det, s, f"AUC {fmt(a)} per {[round(v, 3) if v else None for v in per.values()]} thr {tn['thr']:.3f} run {tn['min_run']}"
                  + (f" | AMI-full CV AUC {row['auc_ami_full_cv']:.3f} F1 {fmt(row['ami_full_cv']['w_f1'])}" if "auc_ami_full_cv" in row else ""))
    # oracle + moment triggers on DEV items (26 talks-over moments)
    print("\nmoment metric on DEV items (talks-over moments only | all moments)")
    S["oracle overlap (truth)"] = {n: recs[n]["lab"].astype(float) for n in names}
    S[CONTROL] = {n: np.ones(recs[n]["nw"]) for n in names}
    for det, sc in S.items():
        if not all(n in sc for n in names):
            continue
        thr = res["detectors"].get(det, {}).get("tune", {}).get("thr", 0.5)
        rows = []
        for mode, kw in TRIGGER_GRID:
            if mode == "mid":
                kw = {**kw, "latency_s": 0.5 + LATENCY_S.get(det, 0.0)}
            ct = [moments_for(recs[n], trigger_fires(recs[n], sc[n] >= thr, mode, **kw), "talks-over") for n in names]
            ca = [moments_for(recs[n], trigger_fires(recs[n], sc[n] >= thr, mode, **kw), None) for n in names]
            st, sa = summarize(ct), summarize(ca)
            rows.append({"mode": mode, **kw, "talk": st, "all": sa})
        res["triggers"][det] = rows
        res.setdefault("trigger_best", {})[det] = {
            mode: {k: v for k, v in max((x for x in rows if x["mode"] == mode), key=lambda x: x["talk"]["m_lift"]).items()
                   if k not in ("talk", "all", "mode")}
            for mode in ("mid", "turn_self", "turn_any")}
        for mode in ("mid", "turn_self", "turn_any", "turn_truthself"):
            b = max((x for x in rows if x["mode"] == mode), key=lambda x: x["talk"]["m_lift"])
            print(f"{det:28} {mode:9} best {({k: v for k, v in b.items() if k not in ('talk', 'all', 'mode')})} "
                  f"talk-over hit {b['talk']['m_hit_rate']:.3f} chance {b['talk']['m_chance']:.3f} lift {b['talk']['m_lift']:+.3f} "
                  f"fires/h {b['talk']['m_fires_h']:.0f} | all lift {b['all']['m_lift']:+.3f}")
    print("\nper-turn: does detected overlap pick the turns holding a true talk-over? (DEV items)")
    res["turns"] = {}
    for det, sc in S.items():
        if not all(n in sc for n in names) or det == CONTROL:
            continue
        thr = res["detectors"].get(det, {}).get("tune", {}).get("thr", 0.5)
        t = turn_eval(recs, names, sc, thr)
        print_turn(det, t)
        res["turns"][det] = {k: {kk: vv for kk, vv in v.items() if kk != "counts"} for k, v in t.items()}
    cs = [moments_for(recs[n], trigger_fires(recs[n], None, "shipped"), "talks-over") for n in names]
    print("shipped trigger on DEV items, talks-over:", {k: round(v, 3) for k, v in summarize(cs).items() if v is not None})
    (out / "dev_table.json").write_text(json.dumps(res, indent=1, default=float))

BINARY = ("chg<0.2s (baseline)", "word intervals intersect", "phone turn chg<0.2s")
BASELINE = "chg<0.2s (baseline)"


def direct_events_for(det: str, r: dict) -> list[float] | None:
    if det == "phone turn chg<0.2s":
        return gap_filter(phone_change_times(r["timing"]["rows"]), 3.0)
    if det in BINARY:
        return gap_filter(osig.speaker_change_times(r["words"], 0.2 if det == BASELINE else 0.0), 3.0)
    return None


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, (float, np.floating)):
        return round(float(d), 4)
    return d


def test(out: Path) -> None:
    """Score TEST once with the thresholds / trigger settings frozen in prereg.json."""
    pre = json.loads((out / "prereg.json").read_text())
    recs = load_all(out)
    S = detector_scores(recs, final=True, cache=out / "scores_final.npz")
    add_fusion(S, recs, final=True, out=out)
    truth_items = [n for n, r in recs.items() if r["split"] == "test" and r["speakers"] is not None]
    all_items = [n for n, r in recs.items() if r["split"] == "test"]
    S[CONTROL] = {n: np.ones(recs[n]["nw"]) for n in all_items}
    # DIAGNOSTIC: perfect overlap knowledge where the corpus has speaker truth (silent on CONFER)
    S["oracle overlap (truth)"] = {n: (recs[n]["lab"].astype(float) if recs[n]["speakers"] is not None else np.zeros(recs[n]["nw"]))
                                   for n in all_items}
    res: dict = {"n_recordings_truth": len(truth_items), "n_recordings_moments": len(all_items),
                 "minutes_truth": round(sum(recs[n]["dur"] for n in truth_items) / 60, 1),
                 "windows": int(sum(recs[n]["nw"] for n in truth_items)),
                 "events": int(sum(len(recs[n]["events"]) for n in truth_items)), "detectors": {}, "triggers": {},
                 "per_recording": {}}
    counts: dict[str, list[dict]] = {}
    for det, tn in pre["detectors"].items():
        sc = S[det]
        direct = {n: direct_events_for(det, recs[n]) for n in truth_items} if det in BINARY else None
        counts[det] = score_detector(recs, truth_items, sc, tn["thr"], tn["min_run"], direct_events=direct,
                                     latency_s=LATENCY_S.get(det, 0.0))
    for det, c in counts.items():
        s = summarize(c)
        row = {"test": s, "ci": bootstrap(c), "tune": pre["detectors"][det],
               "auc_pooled": auc(np.concatenate([S[det][n] for n in truth_items]),
                                 np.concatenate([recs[n]["lab"] for n in truth_items])),
               "by_corpus": {}}
        if det != BASELINE:
            row["ci_vs_baseline"] = bootstrap(c, counts[BASELINE])
        for corp in ("ami", "chime6", "sbcsae"):
            idx = [i for i, n in enumerate(truth_items) if recs[n]["corpus"] == corp]
            row["by_corpus"][corp] = summarize([c[i] for i in idx])
        res["detectors"][det] = row
        res["per_recording"][det] = {n: {**summarize([c[i]]), "auc": auc(S[det][n], recs[n]["lab"])}
                                     for i, n in enumerate(truth_items)}
        print_row(det, s, f"AUC {fmt(row['auc_pooled'])} | F1 CI {row['ci'].get('w_f1')} event-F1 CI {row['ci'].get('e_f1')}"
                  + (f" | vs baseline win-F1 {row['ci_vs_baseline'].get('w_f1')} event-F1 {row['ci_vs_baseline'].get('e_f1')}" if det != BASELINE else ""))
    # secondary: the two full held-out AMI meetings (audio detectors only)
    full = [n for n, r in recs.items() if r["split"] == "test_full"]
    res["ami_full_test"] = {}
    for det, tn in pre["detectors"].items():
        if det in BINARY or not all(n in S[det] for n in full):
            continue
        c = score_detector(recs, full, S[det], tn["thr"], tn["min_run"], latency_s=LATENCY_S.get(det, 0.0))
        res["ami_full_test"][det] = {**summarize(c), "auc": float(np.mean([auc(S[det][n], recs[n]["lab"]) for n in full]))}
    # per-turn: does detected overlap pick the turns that hold a true talk-over?
    print("\nper-turn on TEST (recordings with speaker truth)")
    res["turns"] = {}
    for det, mins in pre["turn_min_ovl"].items():
        thr = pre["detectors"].get(det, {}).get("thr", 0.5)
        row = {}
        for key in ("any", "wearer"):
            t = turn_eval(recs, truth_items, S[det], thr, mins[key])[key]
            row[key] = {k: v for k, v in t.items() if k != "counts"}
            row[key]["ci"] = bootstrap(t["counts"])
        res["turns"][det] = row
        print_turn(det, row)
    # moment metric, all 19 held-out conversations
    print("\nmoment metric on TEST (19 conversations)")
    ctl = pre["control_trigger"]
    ctl_fires = {n: trigger_fires(recs[n], S[CONTROL][n] >= 0.5, ctl["mode"], **ctl["kw"]) for n in all_items}
    ctl_t = [moments_for(recs[n], ctl_fires[n], "talks-over") for n in all_items]
    ctl_a = [moments_for(recs[n], ctl_fires[n], None) for n in all_items]
    ship_t = [moments_for(recs[n], trigger_fires(recs[n], None, "shipped"), "talks-over") for n in all_items]
    ship_a = [moments_for(recs[n], trigger_fires(recs[n], None, "shipped"), None) for n in all_items]
    res["triggers"]["shipped"] = {"talk": summarize(ship_t), "talk_ci": bootstrap(ship_t), "all": summarize(ship_a), "all_ci": bootstrap(ship_a)}
    for trig in pre["triggers"]:
        det, mode, kw = trig["det"], trig["mode"], trig["kw"]
        thr = pre["detectors"].get(det, {}).get("thr", 0.5)
        fires = {n: trigger_fires(recs[n], S[det][n] >= thr, mode, **kw) for n in all_items}
        both = {n: sorted(set(fires[n]) | set(trigger_fires(recs[n], None, "shipped"))) for n in all_items}
        ct = [moments_for(recs[n], fires[n], "talks-over") for n in all_items]
        ca = [moments_for(recs[n], fires[n], None) for n in all_items]
        cb = [moments_for(recs[n], both[n], None) for n in all_items]
        key = trig["name"]
        res["triggers"][key] = {
            "det": det, "mode": mode, "kw": kw, "primary": bool(trig.get("primary")),
            "talk": summarize(ct), "talk_ci": bootstrap(ct), "talk_ci_vs_shipped": bootstrap(ct, ship_t),
            "talk_ci_vs_control": bootstrap(ct, ctl_t), "all_ci_vs_control": bootstrap(ca, ctl_a),
            "all": summarize(ca), "all_ci": bootstrap(ca), "all_ci_vs_shipped": bootstrap(ca, ship_a),
            "shipped_plus": summarize(cb), "shipped_plus_ci_vs_shipped": bootstrap(cb, ship_a),
            "talk_by_corpus": {corp: summarize([c for c, n in zip(ct, all_items) if recs[n]["corpus"] == corp and c["moments"]] or [moment_counts([], [], 1, 1.5, 6)])
                               for corp in ("ami", "chime6", "sbcsae")},
        }
        t = res["triggers"][key]
        print(f"{key:44} talk-over hit {t['talk']['m_hit_rate']:.3f} chance {t['talk']['m_chance']:.3f} lift {t['talk']['m_lift']:+.3f} "
              f"CI {t['talk_ci'].get('m_lift')} vs shipped {t['talk_ci_vs_shipped'].get('m_lift')} vs every-wearer-turn {t['talk_ci_vs_control'].get('m_lift')} fires/h {t['talk']['m_fires_h']:.0f} "
              f"| all-moments lift {t['all']['m_lift']:+.3f} CI {t['all_ci'].get('m_lift')} | shipped+ lift {t['shipped_plus']['m_lift']:+.3f}")
    t = res["triggers"]["shipped"]
    print(f"{'shipped':44} talk-over hit {t['talk']['m_hit_rate']:.3f} lift {t['talk']['m_lift']:+.3f} CI {t['talk_ci'].get('m_lift')} | all-moments lift {t['all']['m_lift']:+.3f} CI {t['all_ci'].get('m_lift')}")
    (out / "test_table.json").write_text(json.dumps(_round(res), indent=1, default=float))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "feats", "pyannote", "pyannote-stride", "dev", "test"])
    ap.add_argument("--main", type=Path, default=HERE.parents[2])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--chunk-s", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.main, a.out)
    elif a.cmd == "feats":
        feats(a.out, a.only)
    elif a.cmd == "pyannote":
        pyannote_scores(a.out, a.only, chunk_s=a.chunk_s)
    elif a.cmd == "pyannote-stride":
        pyannote_stride_scores(a.out, a.only)
    elif a.cmd == "dev":
        dev(a.out)
    elif a.cmd == "test":
        test(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

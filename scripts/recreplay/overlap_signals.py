"""Overlapped-speech ("two people talking at once") signals for one mixed channel.

Pure numpy, no model. Three families, all CAUSAL (a value for time ``t`` uses
audio / words that ended at or before ``t``):

* truth helpers  - per-speaker intervals -> "overlap now" window labels and
                   "talk-over started" events (``window_labels``, ``talkover_events``).
* transcript     - what a diarized word stream gives away: a speaker change
                   with a near-zero gap, word intervals of two speakers that
                   intersect, A-B-A flips, low word confidence
                   (``transcript_window_features``, ``speaker_change_times``).
* audio          - frame features of the single mixed channel: energy,
                   spectral flux, flatness, a harmonic-comb pitch salience,
                   and the salience of a SECOND pitch in the residual
                   (``frame_features`` -> ``audio_window_features``).

``events_from_windows`` turns per-window scores into causal fire times.

RESEARCH TOOLING for scripts/recreplay/overlap_eval.py. Nothing here is wired
into the live pipeline.
"""

from __future__ import annotations

import numpy as np

WIN_S = 0.5                    # "overlap now" window / hop
MIN_OVERLAP_IN_WIN_S = 0.25    # a window is positive when >= this much of it has 2+ voices
EVENT_PRE_S = 0.5              # a fire counts for a talk-over event from this long before its start
EVENT_POST_S = 3.0             # ... to this long after
TALKOVER_MIN_NEW_S = 1.5       # the incoming speaker keeps going at least this long
TALKOVER_MIN_LEFT_S = 1.0      # the interrupted speaker still had this long to go
EVENT_MERGE_S = 3.0

SR = 16000
N_FFT = 1024
HOP = 256                      # 16 ms
F0_GRID = np.geomspace(70.0, 400.0, 48)


# ---------------------------------------------------------------------------
# truth
# ---------------------------------------------------------------------------

def merge_intervals(iv: list[tuple[float, float]], gap_s: float = 0.0) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a - out[-1][1] <= gap_s:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([float(a), float(b)])
    return out


def activity_grid(speakers: dict[str, list], dur: float, step: float = 0.01) -> np.ndarray:
    """(n_speakers, n_steps) bool: who is speaking in each ``step``."""
    n = int(np.ceil(dur / step))
    g = np.zeros((len(speakers), n), dtype=bool)
    for k, iv in enumerate(speakers.values()):
        for a, b in iv:
            i, j = max(0, int(round(a / step))), min(n, int(round(b / step)))
            if j > i:
                g[k, i:j] = True
    return g


def window_labels(speakers: dict[str, list], dur: float, win_s: float = WIN_S,
                  min_overlap_s: float = MIN_OVERLAP_IN_WIN_S, step: float = 0.01) -> dict:
    """Per window [k*win, (k+1)*win): seconds with 2+ voices, seconds with any voice,
    and the boolean label."""
    g = activity_grid(speakers, dur, step)
    cnt = g.sum(axis=0)
    per = int(round(win_s / step))
    nw = len(cnt) // per
    two = (cnt[: nw * per] >= 2).reshape(nw, per).sum(axis=1) * step
    one = (cnt[: nw * per] >= 1).reshape(nw, per).sum(axis=1) * step
    return {"overlap_s": two, "speech_s": one, "label": two >= min_overlap_s - 1e-9}


def talkover_events(speakers: dict[str, list], *, only: str | None = None,
                    min_new_s: float = TALKOVER_MIN_NEW_S, min_left_s: float = TALKOVER_MIN_LEFT_S,
                    merge_s: float = EVENT_MERGE_S) -> list[float]:
    """Start times where a speaker begins a >= ``min_new_s`` stretch while
    someone else, already talking, still has >= ``min_left_s`` to go (the
    replay corpus's "talks-over" rule, for any speaker or ``only`` one)."""
    ts: list[float] = []
    for who, iv in speakers.items():
        if only is not None and who != only:
            continue
        for a, b in iv:
            if b - a < min_new_s:
                continue
            for other, jv in speakers.items():
                if other == who:
                    continue
                if any(c < a and d >= a + min_left_s for c, d in jv):
                    ts.append(float(a))
                    break
    ts.sort()
    out: list[float] = []
    for t in ts:
        if not out or t - out[-1] >= merge_s:
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# transcript (diarized words: [{start, end, speaker, confidence, word}])
# ---------------------------------------------------------------------------

def speaker_change_times(words: list[dict], max_gap_s: float = 0.2) -> list[float]:
    """Times (start of the new speaker's word) of a speaker change whose gap
    to the previous speaker's last word is < ``max_gap_s`` (negative = the
    word intervals intersect)."""
    ws = sorted(words, key=lambda w: (w["start"], w["end"]))
    out = []
    for p, q in zip(ws, ws[1:]):
        if p["speaker"] != q["speaker"] and q["start"] - p["end"] < max_gap_s:
            out.append(float(q["start"]))
    return out


TRANSCRIPT_FEATURES = ("chg_tight", "chg_any", "neg_gap", "aba", "min_gap", "n_words", "conf_mean", "conf_min",
                       "unfinished_chg", "n_speakers")


def transcript_window_features(words: list[dict], dur: float, win_s: float = WIN_S, look_s: float = 1.5) -> np.ndarray:
    """One row per window; each feature looks at words that START within
    ``look_s`` before the window's END (causal)."""
    ws = sorted(words, key=lambda w: (w["start"], w["end"]))
    nw = int(dur // win_s)
    st = np.array([w["start"] for w in ws], dtype=float)
    X = np.zeros((nw, len(TRANSCRIPT_FEATURES)))
    changes = []  # (t, gap, unfinished)
    for p, q in zip(ws, ws[1:]):
        if p["speaker"] != q["speaker"]:
            unfinished = not str(p.get("word", "")).rstrip().endswith((".", "?", "!"))
            changes.append((q["start"], q["start"] - p["end"], unfinished))
    ct = np.array([c[0] for c in changes], dtype=float)
    for k in range(nw):
        t1 = (k + 1) * win_s
        t0 = t1 - look_s
        i, j = np.searchsorted(st, t0), np.searchsorted(st, t1)
        ci, cj = np.searchsorted(ct, t0), np.searchsorted(ct, t1)
        ch = changes[ci:cj]
        seg = ws[i:j]
        spk = [w["speaker"] for w in seg]
        aba = sum(1 for a, b, c in zip(spk, spk[1:], spk[2:]) if a == c and a != b)
        conf = [w.get("confidence") for w in seg if w.get("confidence") is not None]
        X[k] = (
            sum(1 for c in ch if c[1] < 0.2), len(ch), sum(1 for c in ch if c[1] < 0.0), aba,
            min([c[1] for c in ch], default=2.0), len(seg),
            float(np.mean(conf)) if conf else 1.0, float(np.min(conf)) if conf else 1.0,
            sum(1 for c in ch if c[2] and c[1] < 0.2), len(set(spk)),
        )
    return X


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------

def _comb_matrix(sr: int = SR, n_fft: int = N_FFT, fmax: float = 3000.0) -> np.ndarray:
    """(n_f0, n_bins) harmonic comb with Gaussian teeth (width grows with f0)."""
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    C = np.zeros((len(F0_GRID), len(freqs)))
    for i, f0 in enumerate(F0_GRID):
        sig = max(12.0, 0.04 * f0)
        for h in range(1, int(fmax // f0) + 1):
            C[i] += np.exp(-0.5 * ((freqs - h * f0) / sig) ** 2)
    C[:, freqs > fmax] = 0.0
    return np.clip(C, 0.0, 1.0)


_COMB = None

FRAME_FEATURES = ("e_db", "flux", "flat", "centroid", "sal1", "sal2", "resid", "f0_1", "f0_2", "sal2_rel")


def frame_features(pcm: np.ndarray, sr: int = SR) -> np.ndarray:
    """(n_frames, len(FRAME_FEATURES)); frame k covers samples [k*HOP, k*HOP+N_FFT)."""
    global _COMB
    if _COMB is None:
        _COMB = _comb_matrix(sr)
    x = np.asarray(pcm, dtype=np.float32)
    if len(x) < N_FFT:
        return np.zeros((0, len(FRAME_FEATURES)))
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    win = np.hanning(N_FFT).astype(np.float32)
    out = np.zeros((n, len(FRAME_FEATURES)), dtype=np.float32)
    freqs = np.arange(N_FFT // 2 + 1) * sr / N_FFT
    band = (freqs >= 60) & (freqs <= 3000)
    prev = None
    B = 4096
    for s in range(0, n, B):
        fr = x[idx[s:s + B]] * win
        mag = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
        e = (fr ** 2).mean(axis=1)
        e_db = 10 * np.log10(e + 1e-10)
        lm = np.log1p(100 * mag)
        lag = np.vstack([prev if prev is not None else lm[:1], lm[:-1]])
        prev = lm[-1:]
        flux = np.maximum(lm - lag, 0).mean(axis=1)
        p = mag ** 2 + 1e-12
        flat = np.exp(np.log(p[:, band]).mean(axis=1)) / p[:, band].mean(axis=1)
        cen = (p * freqs).sum(axis=1) / p.sum(axis=1)
        mb = mag * band
        tot = mb.sum(axis=1) + 1e-9
        S = mb @ _COMB.T                                   # energy under each comb
        i1 = S.argmax(axis=1)
        sal1 = S[np.arange(len(S)), i1] / tot
        resid = mb * (1.0 - _COMB[i1])
        rtot = resid.sum(axis=1) + 1e-9
        S2 = resid @ _COMB.T
        # ignore candidates harmonically tied to the first pitch (octave / fifth errors)
        ratio = F0_GRID[None, :] / F0_GRID[i1][:, None]
        tied = np.zeros_like(S2, dtype=bool)
        for r in (0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 1 / 3):
            tied |= np.abs(np.log2(ratio / r)) < 0.08
        S2 = np.where(tied, 0.0, S2)
        i2 = S2.argmax(axis=1)
        sal2 = S2[np.arange(len(S2)), i2] / tot
        out[s:s + B] = np.stack([e_db, flux, flat, cen, sal1, sal2, rtot / tot, F0_GRID[i1], F0_GRID[i2],
                                 S2[np.arange(len(S2)), i2] / rtot], axis=1)
    return out


def audio_window_names(context: int = 2) -> list[str]:
    base = []
    for f in FRAME_FEATURES:
        base += [f"{f}_mean", f"{f}_std", f"{f}_max"]
    base += ["e_rel", "voiced_frac", "two_pitch_frac", "f0_jump", "e_range"]
    names = list(base)
    for c in range(1, context + 1):
        names += [f"{b}_p{c}" for b in base]
    return names


def audio_window_features(ff: np.ndarray, dur: float, win_s: float = WIN_S, sr: int = SR, context: int = 2) -> np.ndarray:
    """One row per window from frames that END inside it, plus the same
    statistics of the previous ``context`` windows (causal)."""
    nw = int(dur // win_s)
    nb = len(FRAME_FEATURES) * 3 + 5
    base = np.zeros((nw, nb), dtype=np.float32)
    ends = (np.arange(len(ff)) * HOP + N_FFT) / sr
    e = ff[:, 0] if len(ff) else np.zeros(0)
    # causal running loudness reference: median energy of all earlier speech-like frames
    ref = np.full(nw, -60.0)
    for k in range(nw):
        a, b = np.searchsorted(ends, k * win_s, side="right"), np.searchsorted(ends, (k + 1) * win_s, side="right")
        if k > 0:
            past = e[:a]
            loud = past[past > np.percentile(past, 60)] if len(past) > 50 else past
            ref[k] = float(np.median(loud)) if len(loud) else -60.0
        if b <= a:
            continue
        w = ff[a:b]
        row = []
        for j in range(len(FRAME_FEATURES)):
            row += [w[:, j].mean(), w[:, j].std(), w[:, j].max()]
        voiced = w[:, 4] > 0.45
        two = voiced & (w[:, 9] > 0.45)
        f0 = w[voiced, 7]
        row += [w[:, 0].mean() - ref[k], voiced.mean(), two.mean(),
                float(np.abs(np.diff(np.log2(f0))).mean()) if len(f0) > 2 else 0.0,
                float(np.percentile(w[:, 0], 90) - np.percentile(w[:, 0], 10))]
        base[k] = row
    parts = [base]
    for c in range(1, context + 1):
        sh = np.zeros_like(base)
        sh[c:] = base[:-c]
        parts.append(sh)
    return np.hstack(parts)


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------

def events_from_windows(pos: np.ndarray, win_s: float = WIN_S, min_run: int = 2, refractory_s: float = 3.0,
                        latency_s: float = 0.0) -> list[float]:
    """Causal fires: when ``min_run`` consecutive windows are positive, fire at
    the END of the window that completes the run (+ ``latency_s``); then stay
    quiet for ``refractory_s`` and until the run has broken."""
    fires: list[float] = []
    run = 0
    armed = True
    for k, p in enumerate(np.asarray(pos, dtype=bool)):
        if p:
            run += 1
            if run >= min_run and armed:
                t = (k + 1) * win_s + latency_s
                if not fires or t - fires[-1] >= refractory_s:
                    fires.append(t)
                armed = False
        else:
            run = 0
            armed = True
    return fires

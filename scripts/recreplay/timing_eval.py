#!/usr/bin/env python3
"""timing_eval.py - WHEN to nudge: per-turn timing signals vs chance and vs the
shipped trigger gate, at $0 (files only; an optional cached LLM column).

    python scripts/recreplay/timing_eval.py build  --rec <MAIN>/tmp/recordings --out <dir>
    python scripts/recreplay/timing_eval.py dev    --out <dir>          # signal table on DEV
    python scripts/recreplay/timing_eval.py test   --out <dir> --policy <name> [...]

One row per phone turn (``phone.sent`` of a recorded corpus run, i.e. what
the live app really sends: on-device VAD boundaries, live wearer identity,
on-device prosody). Every feature is CAUSAL: it uses the turn itself and
earlier turns only. A policy "fires" on a subset of turns; a fire lands at
the time the recorded cloud line for that turn arrived (turn end + ~2 s).

Two truths, both imperfect, reported side by side:

* ``moments`` - the replay scorer's own metric (score.moments): rule-derived
  corpus moments (wearer talks over someone, transcriber-marked raised voice,
  monologue with a failed cut-in, CONFER raters' conflict peak), hit when a
  fire lands in [anchor - 1.5 s, anchor + 6 s]. Headline = ``lift`` = hit
  rate minus the hit rate of the same fire train at 200 circular offsets.
* ``judge`` - two blind Sonnet judges' rubric-v3 ``timing`` score (0-3) for
  the turn (tmp/recordings/judge). Good moment = both judges >= 2 on TEST
  (the single v3 grade on DEV). Chance = the base rate over all graded turns.

Split: by conversation. DEV = the AMI + CHiME-6 sessions of the 2026-10-10
dev split plus the yt_* runs (ot/X/X-Y0, Gemini-annotated). CONFER and SBCSAE
are evaluation-only, so their old-dev sessions are NOT tuned on (reported as
``extra``). TEST = the 2026-10-10 held_out sessions, untouched.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "server"))

from recreplay import corpus_summary as cs  # noqa: E402
from recreplay import score as score_mod  # noqa: E402
import coach_gate  # noqa: E402
import coach_trigger  # noqa: E402
from recreplay import timing_signals as ts  # noqa: E402

EVAL_ONLY = ("confer_", "sbcsae_")
DEFAULT_LATENCY_S = 1.1


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def _split_of(name: str, splits: dict) -> str:
    if name in splits["held_out"]:
        return "test"
    if name.startswith("yt_"):
        return "dev"
    if name in splits["dev"]:
        return "extra" if name.startswith(EVAL_ONLY) else "dev"
    return "other"


def _judge_labels(rec: Path) -> dict[tuple[str, float], dict]:
    """(item, line arrival time rounded) -> {"a": timing, "b": timing|None}."""
    j = rec / "judge"
    out: dict[str, dict] = {}
    at: dict[str, tuple[str, float]] = {}
    for pool in ("final-H0.jsonl", "dev-L001.jsonl"):
        p = j / pool
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            r = json.loads(ln)
            at[r["id"]] = (r["item"], round(float(r["grader_view"]["arrived_at_s"]), 2))

    def add(path: Path, key: str) -> None:
        if not path.exists():
            return
        for ln in path.read_text().splitlines():
            if not ln.strip():
                continue
            g = json.loads(ln)
            if g.get("timing") is None or g["id"] not in at:
                continue
            out.setdefault(g["id"], {})[key] = int(g["timing"])

    for k in range(4):
        add(j / "heldout_H" / f"gradesA_shard{k}.jsonl", "a")
        add(j / "heldout_H" / f"gradesB_shard{k}.jsonl", "b")
    for k in range(3):
        add(j / "v3dev" / f"grades{k}.jsonl", "a")
    add(j / "v3dev" / "second_judge.jsonl", "b")
    return {at[i]: v for i, v in out.items()}


def rows_for(bundle: dict, split: str, judge: dict) -> dict:
    name = bundle["name"]
    cs.rescore(bundle)
    sc = bundle["score"]
    sent = (bundle.get("phone") or {}).get("sent") or []
    ph_turns = {i: t for i, t in enumerate((bundle.get("phone") or {}).get("turns") or [])}
    line_by_uid: dict[str, dict] = {}
    for ln in sc["lines"]:
        if ln.get("source") == "server" and ln.get("kind") in ("response", "nudge") and ln.get("turn_uid"):
            line_by_uid.setdefault(ln["turn_uid"], ln)
    tracker = ts.TimingTracker()
    # DIAGNOSTIC ONLY: the same features with ground-truth wearer identity (not available live)
    oracle = ts.TimingTracker()
    segs, _src = score_mod.truth_segments(bundle)
    # the shipped trigger gate, replayed exactly as scripts/recreplay/quiet_coach_eval.simulate does
    self_labels: set[str] = set()
    other_labels: set[str] = set()
    utts: list[tuple[float, float, str, str]] = []
    rows = []
    for i, ev in enumerate(sent):
        text = ev.get("text") or ""
        start, end = float(ev["start_time"]), float(ev["end_time"])
        label, is_self = ev["speaker"], ev.get("is_self")
        if is_self is True:
            self_labels.add(label)
            other_labels.discard(label)
            ident = "self"
        elif is_self is False:
            other_labels.add(label)
            self_labels.discard(label)
            ident = "other"
        elif label in self_labels:
            ident = "self"
        elif label in other_labels or self_labels:
            ident = "other"
        else:
            ident = "unknown"
        shipped: tuple[str, ...] = ()
        skip = None
        if text.strip():
            recent = [(u[0], u[1], u[2]) for u in utts[-6:]]
            skip = coach_gate.skip_reason(text, start, end, recent, None)
            if skip is None:
                floor = 0.0
                if ident == "self":
                    fs = start
                    for u in reversed(utts):
                        if not u[2].strip():
                            continue
                        if u[3] not in self_labels or u[0] > end:
                            break
                        fs = min(fs, u[0])
                    floor = end - fs
                shipped = coach_trigger.evaluate(text, is_wearer=ident == "self", wearer_floor_s=floor,
                                                 wearer_floor_before_s=max(0.0, floor - (end - start))).triggers
        utts.append((start, end, text, label))
        pr = ev.get("prosody") or {}
        feats = tracker.observe(ts.Turn(
            start=start, end=end, text=text, speaker=label, ident=ident,
            rms_dbfs=pr.get("rms_dbfs"), pitch_hz=pr.get("pitch_hz"),
            instant_heat=(ph_turns.get(i) or {}).get("instantHeat"),
        ))
        tw = score_mod.wearer_truth(segs, start, end)
        o_ident = "unknown" if tw is None else ("self" if tw else "other")
        o_feats = oracle.observe(ts.Turn(
            start=start, end=end, text=text, speaker=label, ident=o_ident,
            rms_dbfs=pr.get("rms_dbfs"), pitch_hz=pr.get("pitch_hz"),
            instant_heat=(ph_turns.get(i) or {}).get("instantHeat"),
        ))
        ln = line_by_uid.get(ev.get("turn_uid"))
        fire_t = float(ln["at_s"]) if ln else float(ev.get("sent_at_audio_s") or end) + DEFAULT_LATENCY_S
        jl = judge.get((name, round(fire_t, 2))) if ln else None
        rows.append({
            "i": i, "uid": ev.get("turn_uid"), "start": start, "end": end, "fire_t": round(fire_t, 3),
            "text": text, "speaker": label, "ident": ident, "skip": skip,
            "shipped": list(shipped), "importance": (ln or {}).get("importance"),
            "judge_a": (jl or {}).get("a"), "judge_b": (jl or {}).get("b"),
            "f": feats, "truth_ident": o_ident, "f_oracle": o_feats,
        })
    mom = sc["moments"]
    return {
        "name": name, "split": split, "corpus": name.split("_")[0], "dur": float(bundle["audio"]["duration_s"]),
        "anchors": [float(it["anchor_t"]) for it in mom["items"]],
        "rules": [it.get("rule") for it in mom["items"]],
        "pre_s": float(mom["pre_s"]), "window_s": float(mom["window_s"]),
        "truth_source": _src, "h0_fire_times": [float(ln["at_s"]) for ln in sc["lines"] if ln.get("fires")],
        "rows": rows,
    }


def build(rec: Path, out: Path) -> None:
    splits = json.loads((rec / "landscape" / "splits.json").read_text())
    judge = _judge_labels(rec)
    items = []
    paths = sorted((rec / "work").glob("*/run.json")) + sorted((rec / "ot" / "X" / "X-Y0").glob("yt_*/run.json"))
    for run in paths:
        name = run.parent.name
        if name.startswith(cs.CLIP_PREFIX):
            continue
        split = _split_of(name, splits)
        if split == "other":
            continue
        bundle = json.loads(run.read_text())
        if not bundle.get("server") or not (bundle.get("phone") or {}).get("sent"):
            continue
        items.append(rows_for(bundle, split, judge))
    out.mkdir(parents=True, exist_ok=True)
    (out / "turns.json").write_text(json.dumps({"items": items}))
    for sp in ("dev", "extra", "test"):
        its = [i for i in items if i["split"] == sp]
        print(sp, "items", len(its), "min", round(sum(i["dur"] for i in its) / 60, 1),
              "turns", sum(len(i["rows"]) for i in its), "moments", sum(len(i["anchors"]) for i in its),
              "judged", sum(1 for i in its for r in i["rows"] if r["judge_a"] is not None))


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def good_moment(r: dict) -> bool | None:
    """Judge truth for a turn: every available judge scored timing >= 2."""
    js = [x for x in (r.get("judge_a"), r.get("judge_b")) if x is not None]
    if not js:
        return None
    return all(x >= 2 for x in js)


def with_gap(rows: list[dict], fired: list[int], gap_s: float) -> list[int]:
    if not gap_s:
        return fired
    out, last = [], None
    for i in fired:
        t = rows[i]["fire_t"]
        if last is None or t - last >= gap_s:
            out.append(i)
            last = t
    return out


def item_counts(item: dict, fired: list[int]) -> dict:
    rows = item["rows"]
    ft = sorted(rows[i]["fire_t"] for i in fired)
    a = item["anchors"]
    pre, post = item["pre_s"], item["window_s"]
    hits = sum(1 for x in a if any(x - pre <= t <= x + post for t in ft))
    ch = score_mod.chance_hits(a, ft, item["dur"], pre, post) or 0.0
    judged = [r for r in rows if good_moment(r) is not None]
    jf = [rows[i] for i in fired if good_moment(rows[i]) is not None]
    return {"moments": len(a), "hits": hits, "chance_hits": ch, "fires": len(ft), "dur": item["dur"],
            "j_n": len(judged), "j_pos": sum(1 for r in judged if good_moment(r)),
            "j_fired": len(jf), "j_tp": sum(1 for r in jf if good_moment(r))}


def summarize(counts: list[dict]) -> dict:
    s = {k: sum(c[k] for c in counts) for k in counts[0]} if counts else {}
    if not s:
        return {}
    m = s["moments"]
    base = s["j_pos"] / s["j_n"] if s["j_n"] else None
    prec = s["j_tp"] / s["j_fired"] if s["j_fired"] else None
    return {
        "fires": s["fires"], "fires_h": s["fires"] / (s["dur"] / 3600.0) if s["dur"] else None,
        "moments": m, "hit_rate": s["hits"] / m if m else None, "chance_hit_rate": s["chance_hits"] / m if m else None,
        "lift": (s["hits"] - s["chance_hits"]) / m if m else None,
        # hits per expected chance hit: > 1 means fires sit nearer moments than the same train shifted
        "hit_ratio": (s["hits"] / s["chance_hits"]) if s["chance_hits"] else None,
        "j_n": s["j_n"], "j_base": base, "j_fired": s["j_fired"], "j_tp": s["j_tp"], "j_precision": prec,
        "j_recall": s["j_tp"] / s["j_pos"] if s["j_pos"] else None,
        "j_prec_lift": (prec - base) if prec is not None and base is not None else None,
    }


def evaluate(items: list[dict], policy, gap_s: float = 0.0) -> tuple[dict, list[dict]]:
    counts = []
    for it in items:
        fired = with_gap(it["rows"], [r["i"] for r in it["rows"] if policy(r)], gap_s)
        counts.append(item_counts(it, fired))
    return summarize(counts), counts


def bootstrap(counts_a: list[dict], counts_b: list[dict] | None = None, *, keys=("lift", "j_prec_lift", "j_precision", "hit_ratio"),
              n: int = 4000, seed: int = 20261215) -> dict:
    """Percentile 95% intervals, resampling CONVERSATIONS. With ``counts_b``
    the interval is for (a - b), paired by conversation."""
    rng = np.random.default_rng(seed)
    k = len(counts_a)
    acc: dict[str, list[float]] = defaultdict(list)
    for _ in range(n):
        idx = rng.integers(0, k, k)
        sa = summarize([counts_a[i] for i in idx])
        sb = summarize([counts_b[i] for i in idx]) if counts_b is not None else None
        for key in keys:
            va = sa.get(key)
            if sb is not None:
                vb = sb.get(key)
                if va is not None and vb is not None:
                    acc[key].append(va - vb)
            elif va is not None:
                acc[key].append(va)
    return {key: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) > n * 0.5 else None
            for key, v in acc.items()}


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    i = 0
    rsum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rsum += r * sum(1 for x in allv[i:j] if x[1] == 1)
        i = j
    return (rsum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------

def p_shipped(r: dict) -> bool:
    return bool(r["shipped"])


def p_every(r: dict) -> bool:
    return bool(r["text"].strip())


def p_importance80(r: dict) -> bool:
    imp = r.get("importance")
    if imp is None:
        return False
    if r["ident"] == "unknown":
        imp = min(imp, 72)
    return imp >= 80 and len(re.findall(r"\w+", r["text"])) >= 3


def make_signal_policy(names: tuple[str, ...], cfg: ts.TimingConfig | None = None):
    cfg = cfg or ts.TimingConfig()

    def pol(r: dict) -> bool:
        if r.get("skip") is not None or not r["text"].strip():
            return False
        got = ts.signals(r["f"], cfg)
        return any(n in got for n in names)
    return pol


def p_or(*ps):
    return lambda r: any(p(r) for p in ps)


POLICIES = {
    "shipped": p_shipped,
    "every_turn": p_every,
    "importance80": p_importance80,
}
for _n in ts.SIGNALS:
    POLICIES[_n] = make_signal_policy((_n,))
    POLICIES[f"shipped+{_n}"] = p_or(p_shipped, make_signal_policy((_n,)))


# ---------------------------------------------------------------------------
# optional LLM "is now a good moment?" gate (claude-haiku-5-5, cached on disk)
# ---------------------------------------------------------------------------

LLM_MODEL = "claude-haiku-5-5"
LLM_CONTEXT_TURNS = 8
LLM_SYSTEM = """You decide WHEN a quiet in-ear conversation coach should speak. You do not write the coaching line.

You see the last turns of a live conversation exactly as a phone heard them: imperfect speech-to-text, and speaker labels that can be wrong. YOU is the person wearing the earpiece. OTHER is anyone else. UNKNOWN means the phone could not tell. Each turn shows when it ended, how long it lasted, the pause before it, and how loud it was compared with the conversation so far.

The coach must stay silent almost all of the time. Score how strongly the moment just after the LAST turn calls for a short private nudge to YOU. A high score needs one of these to be clearly happening:
- cut_in: YOU started talking over someone or cut them off before they finished.
- floor: YOU have been doing nearly all the talking for a long stretch and others cannot get in.
- heat: the exchange is heating up (raised voices, blame, sarcasm, repeated challenges, people talking past each other).
- question: someone asked YOU a direct question and it was left unanswered or brushed aside.
- floor_request: someone asked to speak or to be allowed to finish.

Calm talk, friendly banter, joking, laughter, logistics, storytelling that others are enjoying, short acknowledgements: score low. If the last turn is not YOURS and YOU are simply listening, score low unless the heat is clearly rising.

Reply with JSON only, no other text: {"score": <integer 0-100>, "trigger": "cut_in" | "floor" | "heat" | "question" | "floor_request" | "none"}"""


def llm_user_prompt(rows: list[dict], i: int) -> str:
    out = []
    for r in rows[max(0, i - LLM_CONTEXT_TURNS + 1): i + 1]:
        f = r["f"]
        who = {"self": "YOU", "other": "OTHER", "unknown": "UNKNOWN"}[r["ident"]]
        bits = [f"ends {r['end']:.0f}s", f"{f['dur']:.1f}s long"]
        if f.get("gap_prev") is not None:
            bits.append(f"pause before {max(0.0, f['gap_prev']):.1f}s")
        if f.get("rms_d_session") is not None:
            bits.append(f"loudness {f['rms_d_session']:+.0f} dB")
        out.append(f"[{', '.join(bits)}] {who} ({r['speaker']}): {r['text'].strip() or '(no words heard)'}")
    return "Conversation so far (oldest first):\n" + "\n".join(out) + "\n\nScore the moment just after the last turn."


def _parse_gate(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {"score": int(d.get("score")), "trigger": str(d.get("trigger") or "none")}
    except (ValueError, TypeError):
        return None


def run_llm(out: Path, split: str, max_calls: int) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from llm_cache import LLMResponseCache
    from llm_client import LLMClient

    client = LLMClient(LLM_MODEL)
    cache = LLMResponseCache(client, cache_dir=out / "llm_cache")
    items = load(out, split)
    jobs = [(it["name"], it["rows"], r["i"]) for it in items for r in it["rows"]
            if r.get("skip") is None and r["text"].strip()]
    if len(jobs) > max_calls:
        raise SystemExit(f"{len(jobs)} calls > --max-calls {max_calls}")

    def one(job):
        name, rows, i = job
        try:
            txt = cache.complete(LLM_SYSTEM, llm_user_prompt(rows, i), max_tokens=60)
        except Exception as e:  # noqa: BLE001 - reported, never replaced with a made-up score
            return name, i, None, repr(e)[:200]
        return name, i, _parse_gate(txt), None

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs))
    path = out / "llm_gate.json"
    store = json.loads(path.read_text()) if path.exists() else {}
    bad = 0
    for name, i, g, err in res:
        if g is None:
            bad += 1
            if bad <= 3:
                print("unavailable:", name, i, err)
            continue
        store[f"{name}#{i}"] = g
    path.write_text(json.dumps(store))
    u = client.usage_totals
    usd = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) * 1.25
           + u.get("cache_read_input_tokens", 0) * 0.1) * 0.10 / 1e6 + u.get("output_tokens", 0) * 0.50 / 1e6
    print(f"{split}: {len(jobs)} turns, cache {cache.stats}, unavailable {bad}, usage {u}, spend ${usd:.4f}")
    led = out / "spend.json"
    hist = json.loads(led.read_text()) if led.exists() else []
    hist.append({"split": split, "calls": u.get("calls", 0), "usage": u, "usd": round(usd, 5)})
    led.write_text(json.dumps(hist, indent=1))


def attach_llm(out: Path, items: list[dict]) -> None:
    path = out / "llm_gate.json"
    store = json.loads(path.read_text()) if path.exists() else {}
    for it in items:
        for r in it["rows"]:
            g = store.get(f"{it['name']}#{r['i']}")
            r["llm_score"] = None if g is None else g["score"]
            r["llm_trigger"] = None if g is None else g["trigger"]


def p_llm(threshold: int):
    return lambda r: r.get("llm_score") is not None and r["llm_score"] >= threshold


def _oracle(names: tuple[str, ...] | None):
    """DIAGNOSTIC: the signal with ground-truth wearer identity (an upper bound, not shippable)."""
    def pol(r: dict) -> bool:
        if r.get("skip") is not None or not r["text"].strip():
            return False
        if names is None:
            return r.get("truth_ident") == "self"
        return any(n in ts.signals(r["f_oracle"]) for n in names)
    return pol


POLICIES["oracle:wearer_turn"] = _oracle(None)
POLICIES["oracle:wearer_louder"] = _oracle(("wearer_louder",))
POLICIES["wearer_turn"] = lambda r: r.get("skip") is None and bool(r["text"].strip()) and r["ident"] == "self"
POLICIES["wearer_louder|wearer_heat_up"] = make_signal_policy(("wearer_louder", "wearer_heat_up"))
for _t in (50, 60, 70, 80, 90):
    POLICIES[f"llm>={_t}"] = p_llm(_t)
    POLICIES[f"shipped+llm>={_t}"] = p_or(p_shipped, p_llm(_t))


def load(out: Path, split: str) -> list[dict]:
    items = json.loads((out / "turns.json").read_text())["items"]
    items = [i for i in items if i["split"] == split]
    attach_llm(out, items)
    return items


def _fmt(v, f="{:+.3f}"):
    return "   -  " if v is None else f.format(v)


def table(items: list[dict], names: list[str], gap_s: float, boot: bool = False) -> list[dict]:
    base_s, base_c = evaluate(items, POLICIES["shipped"], gap_s)
    out = []
    for n in names:
        s, c = evaluate(items, POLICIES[n], gap_s)
        row = {"policy": n, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}}
        if boot:
            row["ci"] = bootstrap(c)
            row["ci_vs_shipped"] = bootstrap(c, base_c)
        out.append(row)
        print(f"{n:34} fires {s['fires']:4} ({s['fires_h']:6.1f}/h) hit {_fmt(s['hit_rate'], '{:.3f}')} chance {_fmt(s['chance_hit_rate'], '{:.3f}')} "
              f"lift {_fmt(s['lift'])} ratio {_fmt(s['hit_ratio'], '{:.2f}')} | judge prec {_fmt(s['j_precision'], '{:.3f}')} "
              f"({s['j_tp']}/{s['j_fired']}) base {_fmt(s['j_base'], '{:.3f}')} rec {_fmt(s['j_recall'], '{:.3f}')}"
              + (f" | lift CI {row['ci'].get('lift')} precΔ CI {row['ci'].get('j_prec_lift')}" if boot else ""))
    return out


def feature_aucs(items: list[dict]) -> list[dict]:
    """Per-feature AUC against both truths, over turns the coach could answer."""
    keys = sorted({k for it in items for r in it["rows"] for k, v in r["f"].items() if isinstance(v, (int, float, bool))})
    res = []
    for k in keys:
        jp, jn, mp, mn = [], [], [], []
        for it in items:
            for r in it["rows"]:
                v = r["f"].get(k)
                if v is None or not r["text"].strip():
                    continue
                v = float(v)
                g = good_moment(r)
                if g is not None:
                    (jp if g else jn).append(v)
                near = any(a - it["pre_s"] <= r["fire_t"] <= a + it["window_s"] for a in it["anchors"])
                if it["anchors"]:
                    (mp if near else mn).append(v)
        res.append({"feature": k, "auc_judge": auc(jp, jn), "n_judge": [len(jp), len(jn)],
                    "auc_moment": auc(mp, mn), "n_moment": [len(mp), len(mn)]})
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "dev", "test", "aucs", "llm"])
    ap.add_argument("--rec", type=Path, default=HERE.parents[2] / "tmp" / "recordings")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--gap", type=float, default=0.0)
    ap.add_argument("--policy", action="append")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--max-calls", type=int, default=1000)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.rec, a.out)
        return 0
    split = a.split or ("test" if a.cmd == "test" else "dev")
    if a.cmd == "llm":
        run_llm(a.out, split, a.max_calls)
        return 0
    items = load(a.out, split)
    if a.cmd == "aucs":
        res = feature_aucs(items)
        for r in sorted(res, key=lambda r: -abs((r["auc_judge"] or 0.5) - 0.5)):
            print(f"{r['feature']:24} judge AUC {_fmt(r['auc_judge'], '{:.3f}')} {r['n_judge']}  moment AUC {_fmt(r['auc_moment'], '{:.3f}')} {r['n_moment']}")
        if a.json:
            a.json.write_text(json.dumps(res, indent=1))
        return 0
    names = a.policy or list(POLICIES)
    res = table(items, names, a.gap, boot=a.cmd == "test" or bool(a.json))
    if a.json:
        a.json.write_text(json.dumps({"split": split, "gap_s": a.gap, "items": len(items), "rows": res}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

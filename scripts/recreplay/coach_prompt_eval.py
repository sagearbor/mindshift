#!/usr/bin/env python3
"""Blind, per-moment comparison of quiet-coach prompts (overnight 2026-12-15).

Builds on quiet_coach_live_eval.py (PR #215): the same replay bundles, the
same history builder, the same production generation functions and cached,
metered LLM client. What is new:

* a wider, frozen item set ("coach-call moments"), because the 30 replayed
  sessions hold only 17 server-triggered turns (see ``cmd_items``);
* judging by a reader who is NOT the coach model: ``sheet`` writes a blind
  sheet (per moment: what the coach saw + every distinct candidate line from
  the arms being compared, shuffled, no arm names, no importance) and
  ``score`` joins the reader's grades back to the arms;
* the prompt under test is server/coach_prompt_v4.py, run through the same
  audio_pipeline functions the live server calls with the flag on.

    items                    freeze the item list + DEV/TEST split
    gen   --arm A --prompt baseline|v4 --model M --split dev|test [--patch F]
    sheet --split dev --arms a,b [--need-only]
    score --split dev --arms a,b --baseline a

Score per moment (rubric in RUBRIC_coach_prompt.md): right call = 1 (a good
line where one was wanted, or silence where none was), half = 0.5 (silence
where a good line existed, or a harmless but generic line where one was
wanted), wrong = 0 (a bad line, or any line where silence was right).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import quiet_coach_live_eval as q  # noqa: E402  (adds server/ and scripts/ to sys.path)

OUT = Path(os.environ.get("COACH_PROMPT_EVAL_DIR") or (q.MAIN_REPO / "tmp" / "overnight-20261215" / "coach-prompt"))
MANIFEST = HERE.parent / "coach_prompt_items.json"       # ids only (no corpus text), committed
FIXTURES = q.WT / "server" / "tests" / "fixtures" / "replay"
SEED = 20261215
SCENE_SPLIT = {"scene_couple_escalation": "dev", "family_real": "dev",
               "scene_family3": "test", "scene_meeting4": "test"}
ENGLISH = ("ami", "chime6", "sbcsae")
SPEAK_MIN, UNKNOWN_CAP, MIN_WORDS, NUDGE_MIN = q.SPEAK_MIN, q.UNKNOWN_CAP, q.MIN_WORDS, q.NUDGE_MIN
# USD per token (in, out). Haiku 5.5 is priced like 4.5 here on purpose (an
# upper bound; scripts/usage_report.py lists it lower).
PRICE = {"claude-haiku-4-5-20251001": (1e-6, 5e-6), "claude-haiku-5-5": (1e-6, 5e-6)}
CAP_USD = float(os.environ.get("COACH_PROMPT_EVAL_CAP_USD", "1.40"))
_LOCK = threading.Lock()


class Metered:
    """LLMClient wrapper: a hard spend cap on a JSON ledger (estimated from
    characters: 3 chars/token, x1.3 tokens on Haiku 5)."""

    def __init__(self, model: str):
        import llm_client
        self._inner = llm_client.LLMClient(model)
        self.model = model

    def complete(self, system, user, temperature=0.7, max_tokens=512, response_schema=None):
        pin, pout = PRICE[self.model]
        k = 1.3 if "haiku-5" in self.model else 1.0
        led_p = OUT / "spend.json"
        with _LOCK:
            led = json.loads(led_p.read_text()) if led_p.exists() else {"total_usd": 0.0, "calls": 0, "by_model": {}}
            if led["total_usd"] + 0.004 > CAP_USD:
                raise RuntimeError(f"spend cap ${CAP_USD} reached (at ${led['total_usd']:.3f})")
        out = self._inner.complete(system=system, user=user, temperature=temperature,
                                   max_tokens=max_tokens, response_schema=response_schema)
        cost = k * ((len(str(system)) + len(str(user))) / 3.0 * pin + len(out or "") / 3.0 * pout)
        with _LOCK:
            led = json.loads(led_p.read_text()) if led_p.exists() else {"total_usd": 0.0, "calls": 0, "by_model": {}}
            led["total_usd"] += cost
            led["calls"] += 1
            led["by_model"][self.model] = led["by_model"].get(self.model, 0.0) + cost
            led_p.write_text(json.dumps(led, indent=1))
        return out

    def close(self):
        pass


def cached_client(model: str):
    import llm_cache
    (OUT / "llm_cache").mkdir(parents=True, exist_ok=True)
    return llm_cache.LLMResponseCache(Metered(model), cache_dir=OUT / "llm_cache")


# ---------------------------------------------------------------------------
# items
# ---------------------------------------------------------------------------


def _sessions() -> list[dict]:
    """Every session the eval can draw on: PR #215's replay bundles (its
    session split kept as is: dev -> DEV, held_out -> TEST) plus the committed
    scene / real replay fixtures."""
    from quiet_sim import simulate
    out = []
    for it in q.load_items("all"):
        out.append({"item": it["item"], "split": "dev" if it["split"] == "dev" else "test", "source": "replay",
                    "family": it["item"].split("_")[0], "sent": it["sent"], "rows": it["rows"],
                    "settings": it["bundle"].get("settings") or {}, "dur_s": it["dur_s"]})
    for scene, split in SCENE_SPLIT.items():
        d = json.load(open(FIXTURES / f"turn_local_{scene}_earpiece.json"))
        sent = [e for e in d["events"] if e.get("type") == "turn_local"]
        out.append({"item": scene, "split": split, "source": "fixture", "family": "scene", "sent": sent,
                    "rows": simulate(sent, {}), "settings": {},
                    "dur_s": float(sent[-1]["end_time"]) if sent else 0.0})
    return out


def _relaxed_rows(sent):
    from quiet_sim import simulate
    old = {k: os.environ.get(k) for k in ("MINDSHIFT_TRIGGER_HEAT_MIN", "MINDSHIFT_TRIGGER_FLOOR_S")}
    os.environ["MINDSHIFT_TRIGGER_HEAT_MIN"], os.environ["MINDSHIFT_TRIGGER_FLOOR_S"] = "0.5", "20"
    try:
        return simulate(sent, {})
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def cmd_items(a) -> None:
    """Freeze the item list. Strata:

    trig   the turn fires a server trigger at production thresholds (all).
    near   it fires only at relaxed thresholds (heat >= 0.5, floor >= 20 s):
           a stand-in for the phone-reported cues the replay cannot run.
    scene  scripted-scene / real fixture turns (>= 4 words, not a partial the
           next turn repeats); the phone's own "angry" text tone is passed as
           a phone-reported heat trigger. Up to 14 per scene: every hot turn,
           then a seeded sample of the rest.
    ctl    control: a seeded sample of untriggered English corpus turns
           (>= 8 words), the gate-off case; silence is usually right.
    """
    rng = random.Random(SEED)
    items = []
    for s in _sessions():
        rows, sent = s["rows"], s["sent"]
        ok = [i for i, r in enumerate(rows) if r["text"].strip() and r["skip"] is None]
        picked: dict[int, tuple[str, tuple, dict]] = {}
        if s["source"] == "replay":
            relaxed = _relaxed_rows(sent)
            for i in ok:
                if rows[i]["triggers"]:
                    picked[i] = ("trig", tuple(rows[i]["triggers"]), dict(rows[i]["evidence"]))
                elif relaxed[i]["triggers"] and q.words(rows[i]["text"]) >= 4:
                    picked[i] = ("near", tuple(relaxed[i]["triggers"]), dict(relaxed[i]["evidence"]))
            if s["family"] in ENGLISH:
                pool = [i for i in ok if i not in picked and q.words(rows[i]["text"]) >= 8
                        and rows[i]["ident"] in ("self", "other")]
                for i in sorted(rng.sample(pool, min(len(pool), 2 if s["split"] == "dev" else 1))):
                    picked[i] = ("ctl", (), {})
        else:
            cand = []
            for i in ok:
                nxt = rows[i + 1]["text"] if i + 1 < len(rows) else ""
                if q.words(rows[i]["text"]) < 4 or (nxt.startswith(rows[i]["text"]) and nxt != rows[i]["text"]):
                    continue
                cand.append(i)
            hot = [i for i in cand if ((sent[i].get("text_tone") or {}).get("label") == "angry")]
            rest = [i for i in cand if i not in hot]
            keep = hot[:14] + sorted(rng.sample(rest, max(0, min(len(rest), 14 - len(hot[:14])))))
            for i in sorted(keep):
                picked[i] = ("scene", ("heat",) if i in hot else (), {})
        for i in sorted(picked):
            st, trig, ev = picked[i]
            items.append({"id": f"{s['item']}#{i}", "item": s["item"], "i": i, "split": s["split"],
                          "stratum": st, "source": s["source"], "ident": rows[i]["ident"],
                          "triggers": list(trig), "evidence": ev})
    man = {"what": "frozen coach-call moments for coach_prompt_eval.py (ids only)", "seed": SEED,
           "split_rule": "by session: PR #215 dev -> dev, held_out -> test; scenes per SCENE_SPLIT",
           "items": [{k: v for k, v in it.items() if k != "evidence"} for it in items]}
    man["sha256"] = hashlib.sha256(json.dumps(man["items"], sort_keys=True).encode()).hexdigest()
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    from collections import Counter
    print(len(items), "items", dict(Counter((it["split"], it["stratum"]) for it in items)))


def load_eval_items(split: str) -> list[dict]:
    man = json.loads(MANIFEST.read_text())
    full = {it["id"]: it for it in json.loads((OUT / "items.json").read_text())}
    sess = {s["item"]: s for s in _sessions()}
    out = []
    for m in man["items"]:
        if m["split"] != split:
            continue
        s = sess[m["item"]]
        assert s["rows"][m["i"]]["ident"] == m["ident"], f"replay drifted for {m['id']}"
        out.append({**m, "evidence": full[m["id"]]["evidence"], "session": s})
    return out


# ---------------------------------------------------------------------------
# gen
# ---------------------------------------------------------------------------


def _apply_patch(spec: str | None) -> str:
    """``FILE:NAME`` -> run FILE's ``VARIANTS[NAME](coach_prompt_v4)`` (a
    DEV-only way to try a prompt edit without touching the shipped module).
    Returns a short hash of the resulting prompt text for the record."""
    import coach_prompt_v4 as v4
    if spec:
        path, name = spec.rsplit(":", 1)
        sp = importlib.util.spec_from_file_location("v4_variants", path)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        mod.VARIANTS[name](v4)
    blob = "\n".join(v4.system_prompt(i, 50) for i in v4.IDENTITIES)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


async def _gen_one(m: dict, prompt: str, llm) -> dict:
    import audio_pipeline as ap
    import coach_gate
    from models.audio import Utterance

    s, i = m["session"], m["i"]
    row, ev = s["rows"][i], s["sent"][i]
    utt = Utterance(session_id="replay", speaker=ev["speaker"], text=ev["text"],
                    start_time=float(ev["start_time"]), end_time=float(ev["end_time"]))
    hist = q.build_history(s, i)
    tone = ap._tone_context_from_parts(ev.get("text_tone"), ev.get("prosody"))
    ident = row["ident"]
    settings = s["settings"]
    common = dict(history=hist, relationship=settings.get("relationship"),
                  session_context=settings.get("session_context"), library=None, coach_language=None)
    extra = dict(triggers=tuple(m["triggers"]), trigger_evidence=dict(m["evidence"])) if prompt == "v4" else {}
    rec = {"id": m["id"], "item": m["item"], "ident": ident, "line": "", "importance": 0, "all": []}
    try:
        if ident == "self":
            nudge, imp = await ap._generate_nudge(llm, utt, 50, None, None, tone, None, **common, **extra)
            nudge, imp = (nudge, imp) if (nudge and imp >= NUDGE_MIN) else ("", 0)
            lines = [nudge] if nudge else []
        else:
            lines, imp = await ap._generate_suggestions(
                llm, utt, 50, None, None, tone, wearer_unknown=ident == "unknown", **common,
                **({**extra, "identity": ident} if extra else {}))
        lines = coach_gate.scrub_lines([x for x in lines if isinstance(x, str)], set())
        rec["all"] = lines
        rec["line"] = lines[0].strip() if lines else ""
        rec["importance"] = imp if rec["line"] else 0
    except Exception as exc:  # honest failure, never a fabricated line
        rec["error"] = f"{type(exc).__name__}: {exc}"
    eff = min(rec["importance"], UNKNOWN_CAP) if ident == "unknown" else rec["importance"]
    rec["heard"] = bool(rec["line"]) and eff >= SPEAK_MIN and q.words(ev["text"]) >= MIN_WORDS
    return rec


def cmd_gen(a) -> None:
    q.load_env()
    import coach_prompt_v3 as v3
    import coach_prompt_v4 as v4
    os.environ.pop(v3.FLAG, None)
    os.environ.pop(v4.FLAG, None)
    phash = None
    if a.prompt == "v4":
        os.environ[v4.FLAG] = "1"
        phash = _apply_patch(a.patch)
    items = load_eval_items(a.split)
    llm = cached_client(a.model)

    async def run():
        sem = asyncio.Semaphore(4)

        async def one(m):
            async with sem:
                return await _gen_one(m, a.prompt, llm)
        return await asyncio.gather(*[one(m) for m in items])

    recs = asyncio.run(run())
    res = {"arm": a.arm, "prompt": a.prompt, "patch": a.patch, "prompt_sha": phash, "model": a.model,
           "split": a.split, "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "records": recs}
    (OUT / f"gen-{a.arm}-{a.split}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    led = json.loads((OUT / "spend.json").read_text()) if (OUT / "spend.json").exists() else {}
    print(f"{a.arm}/{a.split}: {len(recs)} items, lines {sum(1 for r in recs if r['line'])}, "
          f"heard {sum(1 for r in recs if r['heard'])}, errors {sum(1 for r in recs if r.get('error'))}, "
          f"prompt {phash}; spend so far ${led.get('total_usd', 0):.3f}")


# ---------------------------------------------------------------------------
# blind sheet + grades
# ---------------------------------------------------------------------------


def norm(line: str) -> str:
    return re.sub(r"\s+", " ", (line or "").strip().lower()).strip(" .!")


def _grades(split: str) -> dict:
    p = OUT / f"grades-{split}.json"
    return json.loads(p.read_text()) if p.exists() else {"need": {}, "lines": {}}


def _view(m: dict) -> str:
    s, i = m["session"], m["i"]
    hist = q.build_history(s, i)
    who = {"self": "WEARER", "other": "OTHER", "unknown": "UNKNOWN voice"}[m["ident"]]
    lines = []
    ctx = (s["settings"].get("session_context") or "")[:160]
    if ctx:
        lines.append(f"  setting: {ctx}")
    for t in hist["turns"]:
        lines.append(f"    {t['who']}: {t['text'][:220]}")
    extra = f" floor {round(hist['wearer_floor_s'])}s" if hist["wearer_floor_s"] >= 1 else ""
    lines.append(f"  >> {who}: {s['sent'][i]['text'][:400]}   [trigger: {','.join(m['triggers']) or '-'}{extra}]")
    return "\n".join(lines)


def cmd_sheet(a) -> None:
    items = load_eval_items(a.split)
    arms = [json.loads((OUT / f"gen-{x}-{a.split}.json").read_text()) for x in a.arms.split(",")] if a.arms else []
    g = _grades(a.split)
    rng = random.Random(f"{SEED}-{a.split}-{a.arms}")
    order = list(items)
    rng.shuffle(order)
    out, todo = [], 0
    for n, m in enumerate(order):
        cands = {}
        for arm in arms:
            rec = next(r for r in arm["records"] if r["id"] == m["id"])
            if rec["line"]:
                cands.setdefault(norm(rec["line"]), rec["line"])
        new = {k: v for k, v in cands.items() if f"{m['id']}|{k}" not in g["lines"]}
        need = g["need"].get(m["id"])
        if a.need_only and need:
            continue
        if not a.need_only and not new and need:
            continue
        out.append(f"### {m['id']}   need={need or '?'}")
        out.append(_view(m))
        if not a.need_only:
            old = {k: v for k, v in cands.items() if k not in new}
            for k, v in sorted(old.items()):
                out.append(f"     (graded {g['lines'][m['id'] + '|' + k]}) {v}")
            ks = list(new)
            rng.shuffle(ks)
            for k in ks:
                todo += 1
                out.append(f"     [ ] {new[k]}")
        out.append("")
    p = OUT / f"sheet-{a.split}.txt"
    p.write_text("\n".join(out))
    print(f"wrote {p}: {len(out)} lines, {todo} lines to grade")


def cmd_grade(a) -> None:
    """Merge a hand-written grades file into the store. Format, one per line:
    ``N <item id> y|n`` (need) or ``G|M|B <item id> <line text>``."""
    g = _grades(a.split)
    for raw in Path(a.file).read_text().splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        kind, rest = raw.split(" ", 1)
        if kind == "N":
            iid, v = rest.rsplit(" ", 1)
            assert v in ("y", "n"), raw
            g["need"][iid.strip()] = v
        else:
            assert kind in ("G", "M", "B"), raw
            iid, line = rest.split(" ", 1)
            g["lines"][f"{iid}|{norm(line)}"] = kind
    (OUT / f"grades-{a.split}.json").write_text(json.dumps(g, indent=1, ensure_ascii=False))
    print(f"{a.split}: need {len(g['need'])}, line grades {len(g['lines'])}")


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def item_score(need: str, line: str, grade: str | None) -> float:
    """1 right call, 0.5 half, 0 wrong (see module docstring)."""
    if not line:
        return 1.0 if need == "n" else 0.5
    if need == "n":
        return 1.0 if grade == "G" else 0.0     # a line where silence was right
    return {"G": 1.0, "M": 0.5, "B": 0.0}[grade]


def _boot(per_session: dict[str, list[float]], B: int = 4000, seed: int = SEED):
    rng = random.Random(seed)
    keys = sorted(per_session)
    means = []
    for _ in range(B):
        vals = [v for k in (rng.choice(keys) for _ in keys) for v in per_session[k]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return [round(means[int(0.025 * B)], 3), round(means[int(0.975 * B) - 1], 3)]


def score_arm(gen: dict, items: list[dict], g: dict, scope: str) -> dict:
    recs = {r["id"]: r for r in gen["records"]}
    rows = []
    for m in items:
        r = recs[m["id"]]
        line = r["line"] if (scope == "shown" or r["heard"]) else ""
        need = g["need"][m["id"]]
        grade = g["lines"].get(f"{m['id']}|{norm(line)}") if line else None
        if line and grade is None:
            raise SystemExit(f"ungraded line for {m['id']}: {line}")
        rows.append({"id": m["id"], "item": m["item"], "stratum": m["stratum"], "need": need, "line": line,
                     "grade": grade, "score": item_score(need, line, grade), "error": r.get("error")})
    n = len(rows)
    lines = [r for r in rows if r["line"]]
    by_sess: dict[str, list[float]] = {}
    for r in rows:
        by_sess.setdefault(r["item"], []).append(r["score"])
    return {"n": n, "quality": round(sum(r["score"] for r in rows) / n, 4), "ci95": _boot(by_sess),
            "lines": len(lines), "good": sum(1 for r in lines if r["grade"] == "G"),
            "meh": sum(1 for r in lines if r["grade"] == "M"), "bad": sum(1 for r in lines if r["grade"] == "B"),
            "line_where_silence_right": sum(1 for r in lines if r["need"] == "n"),
            "silent_where_line_wanted": sum(1 for r in rows if not r["line"] and r["need"] == "y"),
            "need_yes": sum(1 for r in rows if r["need"] == "y"),
            "quality_need_yes": _mean([r["score"] for r in rows if r["need"] == "y"]),
            "quality_need_no": _mean([r["score"] for r in rows if r["need"] == "n"]),
            "by_stratum": {st: _mean([r["score"] for r in rows if r["stratum"] == st])
                           for st in sorted({r["stratum"] for r in rows})},
            "errors": sum(1 for r in rows if r["error"]), "rows": rows}


def _mean(v):
    return round(sum(v) / len(v), 4) if v else None


def _paired(a_rows, b_rows, B=4000):
    by: dict[str, list[float]] = {}
    for x, y in zip(a_rows, b_rows):
        assert x["id"] == y["id"]
        by.setdefault(x["item"], []).append(x["score"] - y["score"])
    d = [v for vs in by.values() for v in vs]
    return {"delta": round(sum(d) / len(d), 4), "ci95": _boot(by, B),
            "better": sum(1 for v in d if v > 0), "worse": sum(1 for v in d if v < 0), "same": sum(1 for v in d if v == 0)}


def cmd_score(a) -> None:
    items = load_eval_items(a.split)
    g = _grades(a.split)
    res = {"split": a.split, "n_items": len(items), "arms": {}}
    for x in a.arms.split(","):
        gen = json.loads((OUT / f"gen-{x}-{a.split}.json").read_text())
        res["arms"][x] = {"model": gen["model"], "prompt": gen["prompt"], "patch": gen.get("patch"),
                          "prompt_sha": gen.get("prompt_sha"),
                          **{sc: score_arm(gen, items, g, sc) for sc in ("heard", "shown")}}
    if a.baseline:
        for x, arm in res["arms"].items():
            if x != a.baseline:
                for sc in ("heard", "shown"):
                    arm[sc]["vs_baseline"] = _paired(arm[sc]["rows"], res["arms"][a.baseline][sc]["rows"])
    (OUT / f"score-{a.split}{'-' + a.tag if a.tag else ''}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for x, arm in res["arms"].items():
        for sc in ("heard", "shown"):
            s = arm[sc]
            vs = s.get("vs_baseline")
            print(f"{x:>22} {sc:5} q={s['quality']:.3f} CI{s['ci95']} lines {s['lines']:>2} "
                  f"(G{s['good']} M{s['meh']} B{s['bad']}; {s['line_where_silence_right']} where silence was right) "
                  f"missed {s['silent_where_line_wanted']}/{s['need_yes']}"
                  + (f"  d={vs['delta']:+.3f} CI{vs['ci95']} +{vs['better']}/-{vs['worse']}" if vs else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    g = sub.add_parser("gen")
    g.add_argument("--arm", required=True)
    g.add_argument("--prompt", choices=["baseline", "v4"], required=True)
    g.add_argument("--model", default="claude-haiku-5-5")
    g.add_argument("--split", choices=["dev", "test"], required=True)
    g.add_argument("--patch")
    for name in ("sheet", "score"):
        s = sub.add_parser(name)
        s.add_argument("--split", choices=["dev", "test"], required=True)
        s.add_argument("--arms", default="")
        if name == "sheet":
            s.add_argument("--need-only", action="store_true")
        else:
            s.add_argument("--baseline")
            s.add_argument("--tag", default="")
    gr = sub.add_parser("grade")
    gr.add_argument("--split", choices=["dev", "test"], required=True)
    gr.add_argument("--file", required=True)
    a = ap.parse_args()
    {"items": cmd_items, "gen": cmd_gen, "sheet": cmd_sheet, "grade": cmd_grade, "score": cmd_score}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""End-to-end replay of a recording with MINDSHIFT_COACH_PROMPT_V4 off / on.

coach_prompt_eval.py scores moments in isolation. This drives the REAL server
(main.app, in-process uvicorn, the recording-replay harness's own
``server_run.run_server``) over a recording's frozen phone-side ``turn_local``
stream and audio, in real time, so the live gates apply: the server's
triggers, the 60 s gap, the repeat gate, the speak gate, the speak verifier
(when MINDSHIFT_SPEAK_VERIFIER=1) and earlier coach lines fed back to the
prompt. One process per (item, arm): the flag is set before the server loads.

    run   --item scene_family3|<recordings item> --arm off|on [--verifier 0|1] [--phone-heat]
    sheet                      blind sheet of every final line (arm hidden)

Paid calls go through a metered, cached client: ledger + hard cap in
``$COACH_PROMPT_REGRADE_DIR/spend.json`` (estimated from characters, Haiku 5.5
priced at $1/$5 per million tokens as an upper bound).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import quiet_coach_live_eval as q  # noqa: E402

OUT = Path(os.environ.get("COACH_PROMPT_REGRADE_DIR") or (q.MAIN_REPO / "tmp" / "overnight-20261215" / "coach-prompt-regrade"))
E2E = OUT / "e2e"
MODEL = "claude-haiku-5-5"
CAP_USD = float(os.environ.get("COACH_PROMPT_REGRADE_CAP_USD", "1.20"))
FIXTURES = q.WT / "server" / "tests" / "fixtures" / "replay"
SCENE_AUDIO = q.MAIN_REPO / "tmp" / "testaudio"
SEED = 20261216


class Metered:
    """LLMClient with a cross-process spend cap (fcntl-locked JSON ledger)."""

    def __init__(self, model: str):
        import llm_client
        self._inner = llm_client.LLMClient(model)
        self.model = model

    def _ledger(self, add: float = 0.0, calls: int = 0) -> float:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "spend.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            p = OUT / "spend.json"
            led = json.loads(p.read_text()) if p.exists() else {"total_usd": 0.0, "calls": 0}
            led["total_usd"] += add
            led["calls"] += calls
            if add or calls:
                p.write_text(json.dumps(led, indent=1))
            return led["total_usd"]

    def _check(self) -> None:
        if self._ledger() + 0.004 > CAP_USD:
            raise RuntimeError(f"spend cap ${CAP_USD} reached")

    def _cost(self, system, user, out) -> float:
        return 1.3 * ((len(str(system)) + len(str(user))) / 3.0 * 1e-6 + len(out or "") / 3.0 * 5e-6)

    def complete(self, system, user, **kw):
        self._check()
        out = self._inner.complete(system=system, user=user, **kw)
        self._ledger(self._cost(system, user, out), 1)
        return out

    def stream_complete(self, system, user, **kw):
        self._check()
        buf = []
        try:
            for chunk in self._inner.stream_complete(system=system, user=user, **kw):
                buf.append(chunk)
                yield chunk
        finally:
            self._ledger(self._cost(system, user, "".join(buf)), 1)

    def close(self):
        pass


def _pcm(path: Path):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<i2")


def load_item(name: str) -> dict:
    """turn_locals (+ send times), audio and session settings for a scripted
    scene (committed phone dump + its TTS audio) or a recordings item (its
    frozen phone replay + fixture audio)."""
    from recreplay import phone as phone_mod
    if name.startswith("scene_"):
        d = json.loads((FIXTURES / f"turn_local_{name}_earpiece.json").read_text())
        sent = [x for x in d["events"] if x.get("type") == "turn_local"]
        tl, rel = phone_mod.turn_locals_for_server({"sent": sent}, "pending")
        return {"turn_locals": tl, "releases": rel, "pcm": _pcm(SCENE_AUDIO / f"{name}_tts.m4a"),
                "settings": {}, "source": "scripted scene (TTS audio)"}
    it = next(x for x in q.load_items("all") if x["item"] == name)
    tl, rel = phone_mod.turn_locals_for_server({"sent": it["sent"]}, "pending")
    return {"turn_locals": tl, "releases": rel, "pcm": _pcm(q.REC / "fixtures" / name / "audio.wav"),
            "settings": it["bundle"].get("settings") or {}, "source": f"recordings item ({it['split']})"}


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.rows: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if any(k in msg for k in ("not spoken", "verifier", "repeat", "suppress", "gate")) and len(self.rows) < 400:
            self.rows.append(msg[:300])


def cmd_run(a) -> None:
    q.load_env()
    import coach_prompt_v3 as v3
    import coach_prompt_v4 as v4
    for k in (v3.FLAG, v4.FLAG):
        os.environ.pop(k, None)
    if a.arm == "on":
        os.environ[v4.FLAG] = "1"
    os.environ["MINDSHIFT_SPEAK_VERIFIER"] = a.verifier
    os.environ["MINDSHIFT_MODEL"] = MODEL
    os.environ.setdefault("MINDSHIFT_DB_PATH", tempfile.NamedTemporaryFile(suffix=".db", delete=False).name)
    import llm_cache
    from recreplay import server_run

    item = load_item(a.item)
    n_phone = 0
    if a.phone_heat:
        # Stand-in for the phone-reported heat cue the committed scene dumps do
        # not carry (same rule as coach_prompt_eval.py's "scene" stratum).
        for ev in item["turn_locals"]:
            if ((ev.get("text_tone") or {}).get("label")) == "angry":
                ev["triggers"] = ["heat"]
                n_phone += 1
    cap = _Capture()
    lg = logging.getLogger("audio_pipeline")
    lg.setLevel(logging.DEBUG)
    lg.addHandler(cap)
    llm = llm_cache.LLMResponseCache(Metered(MODEL), cache_dir=OUT / "llm_cache", model=MODEL)
    st = item["settings"]
    cfg = server_run.ServerConfig(mode="earpiece", session_context=st.get("session_context"),
                                  relationship=st.get("relationship"), speed=1.0, llm_client=llm)
    run = server_run.run_server(item["pcm"], item["turn_locals"], item["releases"], cfg)
    lines = []
    for x in run.events:
        ev = x["event"]
        if ev.get("type") == "suggestion" and not ev.get("partial"):
            lines.append({"at_s": x["at_s"], **{k: v for k, v in ev.items() if k not in ("session_id",)}})
    res = {"item": a.item, "arm": a.arm, "flag": os.environ.get(v4.FLAG, ""), "verifier": a.verifier, "model": MODEL,
           "source": item["source"], "phone_heat_standin_turns": n_phone, "audio_s": run.audio_seconds, "wall_s": run.wall_seconds, "error": run.error,
           "session_complete": bool(run.session_complete), "n_turn_local": len(item["turn_locals"]),
           "turns": [{"speaker": t.get("speaker"), "is_self": t.get("is_self"), "start": t.get("start_time"),
                      "end": t.get("end_time"), "text": t.get("text")} for t in item["turn_locals"]],
           "llm": dict(llm.stats), "lines": lines, "gate_log": cap.rows,
           "event_types": sorted({x["event"].get("type") or "?" for x in run.events})}
    E2E.mkdir(parents=True, exist_ok=True)
    (E2E / f"{a.item}-{a.arm}-v{a.verifier}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(f"{a.item} {a.arm}: {len(lines)} final suggestion events, error={run.error}, llm={llm.stats}")


def cmd_sheet(a) -> None:
    """Blind sheet: per item the transcript, then every line either arm
    produced at its time, tagged with an opaque id (arm, speak flag and
    importance live only in the key)."""
    rng = random.Random(SEED)
    out, key = [], {}
    runs = sorted(E2E.glob(f"*-v{a.verifier}.json"))
    items = sorted({json.loads(p.read_text())["item"] for p in runs})
    n = 0
    for it in items:
        rows = []
        for arm in ("off", "on"):
            p = E2E / f"{it}-{arm}-v{a.verifier}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            turns = r["turns"]
            for ln in r["lines"]:
                for text in _texts(ln):
                    rows.append((arm, ln, text))
        rng.shuffle(rows)
        rows.sort(key=lambda x: _line_t(x[1]))
        out.append(f"=== {it}")
        ti = 0
        for arm, ln, text in rows:
            t = _line_t(ln)
            while ti < len(turns) and float(turns[ti]["end"] or 0) <= t + 0.01:
                tt = turns[ti]
                who = "WEARER" if tt["is_self"] else "other"
                out.append(f"  [{float(tt['end']):6.1f}s] {who}: {(tt['text'] or '')[:300]}")
                ti += 1
            n += 1
            key[f"L{n}"] = {"item": it, "arm": arm, "speak": bool(ln.get("speak")), "t": t, "text": text,
                            "importance": ln.get("importance"), "kind": ln.get("kind")}
            out.append(f"      L{n}: {text}")
        for tt in turns[ti:]:
            who = "WEARER" if tt["is_self"] else "other"
            out.append(f"  [{float(tt['end']):6.1f}s] {who}: {(tt['text'] or '')[:300]}")
        out.append("")
    (OUT / f"e2e-blind-v{a.verifier}.txt").write_text("\n".join(out))
    (OUT / f"e2e-key-v{a.verifier}.json").write_text(json.dumps(key, indent=1, ensure_ascii=False))
    print(f"{n} lines over {len(items)} items -> {OUT}/e2e-blind-v{a.verifier}.txt")


def _line_t(ln: dict) -> float:
    for k in ("t", "end_time", "turn_end", "at_s"):
        if isinstance(ln.get(k), (int, float)):
            return float(ln[k])
    return 0.0


def _texts(ln: dict) -> list[str]:
    for k in ("nudge", "text", "line"):
        if isinstance(ln.get(k), str) and ln[k].strip():
            return [ln[k].strip()]
    s = ln.get("suggestions")
    if isinstance(s, list) and s:
        first = s[0]
        return [first.strip() if isinstance(first, str) else str(first.get("text", "")).strip()]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--item", required=True)
    r.add_argument("--arm", choices=["off", "on"], required=True)
    r.add_argument("--verifier", choices=["0", "1"], default="1")
    r.add_argument("--phone-heat", action="store_true",
                   help="mark the phone's 'angry' turns as phone-reported heat triggers (scripted scenes)")
    s = sub.add_parser("sheet")
    s.add_argument("--verifier", choices=["0", "1"], default="1")
    a = ap.parse_args()
    {"run": cmd_run, "sheet": cmd_sheet}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

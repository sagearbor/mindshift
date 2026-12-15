"""Coach scorecard: what the live coach does TODAY on recorded files, as
numbers (scripts/coach_scorecard.py is the command; this is the library).

Two kinds of fixture, both replayed through the real server code
(``server_run.run_server`` -> a local uvicorn serving ``main.app``):

``recording``  a frozen recording (tmp/recordings/fixtures/<name>/, private):
               audio -> the phone's real on-device loop (tsx) -> turn_local
               stream -> the server.  Full pipeline (``pipeline.run``).
``dump``       a committed turn_local dump (server/tests/fixtures/replay/,
               the phone loop's output frozen in git) + its committed WAV ->
               the server.  No tsx, no ECAPA, no private audio: this is what
               the pytest gate runs.

The LLM is ``server/llm_cache.py`` in OFFLINE mode by default: a prompt with
no cached reply is a miss, counted and shown, and the fixture is reported
INCOMPLETE and kept out of the pooled numbers (never a live call, never a
made-up line).  ``record=True`` lets a miss call the real model once and
stores the reply, under a hard spend cap (server/spend_ledger.py).

Definitions (also printed in the report):

* **nudge** = something the wearer perceives: a coach line VOICED in the
  earpiece (server ``suggestion`` with ``speak`` true) or a phone alert BUZZ.
  Lines sent with ``speak: false`` are shown dimmed in the feed and counted
  separately ("shown only"), as are positive buzzes.  The replay's scripted
  on-device lines (replay/fakes.ts) are placeholders and are never counted.
* **addressed to the wearer** = the turn the nudge answers was spoken by the
  wearer (by ground truth when the fixture has it, else the phone's own
  identity call).
* **during wearer / other speech** = who is speaking, by ground truth, at
  the second the nudge is delivered.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED = REPO_ROOT / "server" / "tests" / "fixtures" / "scorecard"
DEFAULT_MODEL = "claude-haiku-5-5"
SCHEMA = "mindshift-coach-scorecard/v1"
CHANNELS = ("voiced", "buzz", "shown", "positive")
DELIVERED = ("voiced", "buzz")


# Every switch that shapes when the coach speaks. A scorecard run starts from
# the PRODUCTION defaults (none of these set), whatever the shell or a test
# harness exported, plus only the overrides it was explicitly given.
_COACH_ENV = re.compile(r"^MINDSHIFT_(TRIGGER|SPEAK|TURN_SKIP|LABEL_SCRUB|LAUGH_SKIP|NATURAL_TURNS)")


@contextmanager
def production_env(overrides: dict[str, str] | None = None):
    saved = dict(os.environ)
    for k in [k for k in os.environ if _COACH_ENV.match(k)]:
        del os.environ[k]
    os.environ.update(overrides or {})
    try:
        yield
    finally:
        for k in [k for k in os.environ if k not in saved]:
            del os.environ[k]
        os.environ.update(saved)


@dataclass
class Fixture:
    name: str
    kind: str                      # recording | dump
    group: str                     # owner | corpus | committed
    path: Path
    spec: dict = field(default_factory=dict)


def main_tmp_recordings() -> Path | None:
    """tmp/recordings of this checkout, or of the main checkout when this
    runs from a git worktree (which has no tmp/)."""
    for d in [REPO_ROOT, *REPO_ROOT.parents][:5]:
        p = d / "tmp" / "recordings"
        if (p / "fixtures").is_dir():
            return p
    return None


def discover(recordings: Path | None, committed: Path | None = COMMITTED) -> list[Fixture]:
    from . import fixture as fixture_mod

    out: list[Fixture] = []
    if committed and (committed / "manifest.json").exists():
        for spec in json.loads((committed / "manifest.json").read_text())["fixtures"]:
            out.append(Fixture(spec["name"], "dump", "committed", committed, spec))
    if recordings and (recordings / "fixtures").is_dir():
        for fx in fixture_mod.list_fixtures(recordings / "fixtures"):
            group = "corpus" if fixture_mod.is_corpus_fixture(fx) else "owner"
            out.append(Fixture(fx.name, "recording", group, fx))
    return out


def unfrozen_inbox(recordings: Path | None) -> dict:
    """Inbox recordings that were never frozen as an offline fixture: the
    scorecard cannot replay them without network, so it names them."""
    if not recordings or not (recordings / "inbox").is_dir():
        return {"count": 0, "by_prefix": {}, "names": []}
    frozen = {p.name for p in (recordings / "fixtures").iterdir()} if (recordings / "fixtures").is_dir() else set()
    names = sorted(p.name for p in (recordings / "inbox").iterdir() if p.is_dir() and p.name not in frozen)
    return {"count": len(names), "by_prefix": dict(Counter(n.split("_")[0] for n in names).most_common()), "names": names}


# ---------------------------------------------------------------------------
# Running one fixture
# ---------------------------------------------------------------------------

def _cache_dir(fx: Fixture, cache_root: Path | None) -> Path:
    if fx.kind == "dump" and cache_root is None:
        return fx.path / "llm_cache"
    assert cache_root is not None, "a recording needs a cache root"
    return cache_root / fx.name


def run_recording(fx: Fixture, *, cache_root: Path, work: Path, model: str, record: bool, speed: float) -> dict:
    from . import fixture as fixture_mod
    from . import pipeline

    inp, baseline = fixture_mod.inputs_from_fixture(fx.path, work)
    opts = fixture_mod.options_from_baseline(baseline)
    cache = _cache_dir(fx, cache_root)
    cache.mkdir(parents=True, exist_ok=True)
    inp.llm_cache_dir = cache
    opts.llm_model = model
    opts.llm_offline = not record
    opts.speed = speed
    opts.skip_ceiling = True
    if inp.profile_path is None and (baseline.get("settings") or {}).get("enroll") == "profile":
        raise SkipFixture("recorded with a voiceprint that is not on this machine")
    bundle = pipeline.run(inp, opts)
    bundle["known_speakers"] = None
    return bundle


class SkipFixture(RuntimeError):
    pass


def _truth_turns(meta: dict) -> tuple[list[dict], str | None]:
    """Scripted / hand-timed speaker turns of a committed scene, and its wearer label."""
    wearer = meta.get("self_speaker") or meta.get("owner_is_speaker")
    turns = meta.get("turns")
    out: list[dict] = []
    if isinstance(turns, list) and turns and "start_time" in turns[0]:
        out = [{"speaker": t["speaker"], "start_time": float(t["start_time"]), "end_time": float(t["end_time"]),
                "text": t.get("text", "")} for t in turns]
    elif isinstance(turns, list) and turns and "duration_sec" in turns[0]:
        t0, gap = 0.0, float(meta.get("silence_gap_sec") or 0.0)
        for t in turns:
            out.append({"speaker": t["speaker"], "start_time": round(t0, 3),
                        "end_time": round(t0 + float(t["duration_sec"]), 3), "text": t.get("text", "")})
            t0 += float(t["duration_sec"]) + gap
    elif isinstance(meta.get("approx_turns"), list):
        out = [{"speaker": t["speaker"], "start_time": float(t["approx_start"]), "end_time": float(t["approx_end"]),
                "text": ""} for t in meta["approx_turns"]]
    if wearer is None:
        for label, info in (meta.get("speakers") or {}).items():
            if isinstance(info, dict) and info.get("is_self"):
                wearer = label
    return out, wearer


def run_dump(fx: Fixture, *, cache_root: Path | None, model: str, record: bool, speed: float) -> dict:
    """Server half only, from a committed turn_local dump."""
    import numpy as np

    from . import audio as audio_mod
    from . import phone as phone_mod
    from . import score as score_mod
    from . import server_run

    spec, base = fx.spec, fx.path
    dump = json.loads((base / spec["dump"]).read_text())
    lat = dump.get("options") or {}
    send_delay = (float(lat.get("stt_final_latency_ms") or 0) + float(lat.get("os_latency_ms") or 0)) / 1000.0
    sent = [{**e, "sent_at_audio_s": round(float(e.get("sent_at_audio_s", float(e["end_time"]) + send_delay)), 3)}
            for e in dump["events"]]
    meta = json.loads((base / spec["meta"]).read_text()) if spec.get("meta") else {}
    if spec.get("wav"):
        pcm = audio_mod.read_wav16(base / spec["wav"])
    else:
        pcm = np.zeros(int(float(spec["duration_s"]) * 16000), dtype="<i2")
    duration = round(len(pcm) / 16000, 3)
    truth, wearer = _truth_turns(meta)
    cache = _cache_dir(fx, cache_root)
    cache.mkdir(parents=True, exist_ok=True)
    mode = dump.get("mode") or "earpiece"
    cfg = server_run.ServerConfig(
        mode=mode, session_context=spec.get("session_context"), relationship=spec.get("relationship"),
        speed=speed, llm_cache_dir=cache, offline=not record, replay_latency=speed == 1.0, llm_model=model,
        stop_timeout_s=60.0,
    )
    phone = {"sent": sent, "haptics": [], "positives": [], "scene": dump.get("scene"), "mode": mode,
             "generated_by": dump.get("generated_by")}
    turn_locals, releases = phone_mod.turn_locals_for_server(phone, "pending")
    server_out, server_error = None, None
    if turn_locals:
        srv = server_run.run_server(pcm, turn_locals, releases, cfg)
        server_out, server_error = srv.as_dict(), srv.error
    bundle = {
        "name": fx.name, "generated_at": datetime.now(timezone.utc).isoformat(), "offline": not record,
        "audio": {"duration_s": duration, "source": spec.get("wav") or "silence"},
        "settings": {"mode": mode, "speed": speed, "session_context": spec.get("session_context"),
                     "relationship": spec.get("relationship")},
        "stt": {"source": "scene script" if truth else "none", "turns": truth},
        "annotations": [], "primary_annotation": None,
        "identity": {"wearer_label": wearer},
        "phone": phone, "phone_error": None, "server": server_out, "server_error": server_error,
        "known_speakers": meta.get("num_speakers_true") or spec.get("known_speakers"),
        "problems": [] if turn_locals else ["no turn_local events: server not run"],
    }
    lines, errors = score_mod.coach_lines(bundle)
    final = [ln for ln in lines if ln["source"] == "server" and ln["latency_ms"] is not None]
    bundle["score"] = {"lines": lines, "errors": errors, "latency": {
        "server_stage_summary": ((server_out or {}).get("session_complete") or {}).get("latency_summary")},
        "_final": len(final)}
    return bundle


# ---------------------------------------------------------------------------
# Measuring a bundle
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (text or "").lower()).strip()


def _during(segs: list[dict], t: float) -> str:
    w = any(s["wearer"] and s["start"] <= t <= s["end"] for s in segs)
    o = any((not s["wearer"]) and s["start"] <= t <= s["end"] for s in segs)
    return "overlap" if w and o else "wearer" if w else "other" if o else "silence"


def _pct(values: list[float], q: float) -> float | None:
    from . import score as score_mod

    return score_mod.percentile(values, q) if values else None


def measure(bundle: dict, *, group: str = "", kind: str = "recording") -> dict:
    """One scorecard row from one replay bundle. Pure (no I/O)."""
    import coach_gate

    from . import score as score_mod

    dur = float((bundle.get("audio") or {}).get("duration_s") or 0.0)
    speed = float((bundle.get("settings") or {}).get("speed") or 1.0)
    sc = bundle.get("score") or {}
    lines = sc.get("lines")
    errors = sc.get("errors")
    if lines is None:
        lines, errors = score_mod.coach_lines(bundle)
    segs, truth_source = score_mod.truth_segments(bundle)
    if (bundle.get("stt") or {}).get("source") == "scene script":
        truth_source = "scene script"
    # "The voice that talks most" is a guess, not ground truth (corpora without speaker
    # labels): who-was-the-wearer numbers then rest on the phone's own call only.
    wearer_method = (bundle.get("identity") or {}).get("method") or ""
    wearer_known = any(s["wearer"] for s in segs) and not wearer_method.startswith("fallback")
    if not wearer_known:
        segs_for_who: list[dict] = []
    else:
        segs_for_who = segs
    phone = bundle.get("phone") or {}
    sent = {t.get("turn_uid"): t for t in phone.get("sent") or []}
    gate = coach_gate.SpeakGate.from_env()

    nudges: list[dict] = []
    for ln in lines:
        if ln["source"] == "server" and ln["kind"] in ("response", "nudge"):
            channel = "voiced" if ln.get("speak") else "shown"
        elif ln["source"] == "phone" and ln["kind"] == "haptic" and ln.get("fires"):
            channel = "buzz"
        elif ln["source"] == "phone" and ln["kind"] == "positive":
            channel = "positive"
        else:
            continue
        turn = sent.get(ln.get("turn_uid")) or {}
        if not turn and ln["source"] == "server":
            # Faster than real time the line can arrive "before" its turn's nominal send
            # second, so score.py finds no turn: fall back to the turn with the same words.
            same = [t for t in sent.values() if t.get("text") == ln.get("utterance_text")]
            turn = same[0] if same else {}
            if turn and ln.get("turn_end_s") is None:
                ln = {**ln, "turn_end_s": float(turn["end_time"])}
        truth_w = None
        if segs_for_who and turn:
            truth_w = score_mod.wearer_truth(segs_for_who, float(turn["start_time"]), float(turn["end_time"]))
        basis = "truth"
        if truth_w is None:
            truth_w, basis = turn.get("is_self"), "phone"
        text = ln.get("text") or ""
        alts = [a for a in (ln.get("all") or []) if a]
        nudges.append({
            "t": ln["at_s"], "channel": channel, "source": ln["source"], "kind": ln["kind"], "text": text,
            "importance": ln.get("importance"),
            # faster than real time, arrival times say nothing about latency
            "latency_ms": ln.get("latency_ms") if speed == 1.0 else None,
            "first_words_ms": ln.get("first_words_ms") if speed == 1.0 else None,
            "from_sent_ms": ln.get("from_sent_ms") if speed == 1.0 else None,
            "turn_end_s": ln.get("turn_end_s"), "answers": ln.get("utterance_text"),
            "answers_speaker": ln.get("turn_speaker"),
            "addressed": "unknown" if truth_w is None else "wearer" if truth_w else "other",
            "addressed_basis": basis if truth_w is not None else None,
            "phone_is_self": turn.get("is_self"),
            "during": _during(segs_for_who, float(ln["at_s"])) if segs_for_who else "unknown",
            "label_leak": ln["source"] == "server" and any(coach_gate.has_label(x) for x in [text, *alts]),
            "empty": ln["source"] == "server" and not text.strip(),
        })
    seen: dict[str, float] = {}
    for n in nudges:
        n["duplicate_of_s"] = None
        if n["source"] != "server" or not _norm(n["text"]):
            continue
        key = _norm(n["text"])
        if key in seen:
            n["duplicate_of_s"] = seen[key]
        else:
            seen[key] = n["t"]

    counts = Counter(n["channel"] for n in nudges)
    delivered = [n for n in nudges if n["channel"] in DELIVERED]
    voiced = sorted((n for n in nudges if n["channel"] == "voiced"), key=lambda n: n["t"])
    ends = [n["turn_end_s"] for n in voiced if n["turn_end_s"] is not None]
    gaps = [round(b - a, 2) for a, b in zip(ends, ends[1:])]
    gap_violations = [g for g in gaps if g < gate.min_gap_s - 0.01] if gate.enabled else []
    per10 = (lambda n: round(n / dur * 600.0, 2)) if dur > 0 else (lambda n: None)

    def share(rows: list[dict], key: str) -> dict:
        c = Counter(r[key] for r in rows)
        return {**{k: c[k] for k in sorted(c)}, "n": len(rows)}

    srv = [n for n in nudges if n["source"] == "server"]
    lat = [n["latency_ms"] for n in srv if n["latency_ms"] is not None]
    first = [n["first_words_ms"] for n in srv if n["first_words_ms"] is not None]
    from_sent = [n["from_sent_ms"] for n in srv if n["from_sent_ms"] is not None]
    buzz_lat = [n["latency_ms"] for n in nudges if n["channel"] == "buzz" and n["latency_ms"] is not None]

    server = bundle.get("server") or {}
    llm = server.get("llm") or {}
    hits, misses, off = int(llm.get("hits") or 0), int(llm.get("misses") or 0), int(llm.get("offline_misses") or 0)

    turns = list(phone.get("sent") or [])
    labels = {t.get("speaker") for t in turns} - {"Unknown", None}
    truth_labels = {s["label"] for s in segs}
    known = bundle.get("known_speakers")
    if known is None and truth_source.startswith("annotation") and truth_labels:
        known = len(truth_labels)
    ref_speakers = len({t["speaker"] for t in (bundle.get("stt") or {}).get("turns") or []}) or None
    tones = Counter(((t.get("text_tone") or {}).get("label") or "none") for t in turns)
    frus = [float((t.get("text_tone") or {}).get("frustration")) for t in turns
            if (t.get("text_tone") or {}).get("frustration") is not None]
    truth_emotions: Counter = Counter()
    for s in segs:
        if s.get("emotion"):
            truth_emotions[s["emotion"]] += max(0.0, s["end"] - s["start"])
    triggers = Counter(x for t in turns for x in (t.get("triggers") or []))
    empty_turns = [t for t in turns if not (t.get("text") or "").strip()]
    on_empty = [n for n in srv if not (n.get("answers") or "").strip()]

    status, why = "ok", None
    if bundle.get("server_error") or bundle.get("phone_error"):
        status, why = "failed", bundle.get("server_error") or bundle.get("phone_error")
    elif not turns:
        status, why = "ok", None        # a silent recording is a valid result: zero nudges
    if status == "ok" and off:
        status = "incomplete"
        why = (f"{off} of {hits + misses} coach prompt(s) had no cached reply for this model: those turns got no line, "
               "so the nudge numbers are a lower bound (re-run with --record to fill the cache)")

    # Phone identity vs ground truth, per turn (only when the wearer is really known).
    ident = None
    if wearer_known and turns:
        verdicts = [(t, score_mod.wearer_truth(segs, float(t["start_time"]), float(t["end_time"]))) for t in turns]
        wearer_turns = [t for t, w in verdicts if w is True]
        false_self = [t for t, w in verdicts if w is False and t.get("is_self") is True]
        ident = {
            "wearer_turns": len(wearer_turns),
            "wearer_recognised": sum(1 for t in wearer_turns if t.get("is_self") is True),
            "false_self": len(false_self),
            "false_self_at_s": [round(float(t["start_time"]), 1) for t in false_self],
            "first_recognised_s": next((round(float(t.get("sent_at_audio_s", t["end_time"])), 1)
                                        for t, w in verdicts if w is True and t.get("is_self") is True), None),
        }

    lanes: dict[str, list] = {}
    if not wearer_known:
        segs = [{**s, "wearer": False} for s in segs]
    for s in segs:
        lanes.setdefault(s["label"], []).append([round(s["start"], 2), round(s["end"], 2)])
    wearer_label = next((s["label"] for s in segs if s["wearer"]), None)

    return {
        "name": bundle.get("name"), "group": group, "kind": kind, "status": status, "status_reason": why,
        "phone_half_replayed": kind == "recording",
        "duration_s": round(dur, 1), "speed": speed, "mode": (bundle.get("settings") or {}).get("mode"),
        "truth_source": truth_source if segs else None, "wearer_known": wearer_known,
        "wearer_method": wearer_method or None,
        "counts": {c: counts.get(c, 0) for c in CHANNELS},
        "nudges": len(delivered), "nudges_per_10min": per10(len(delivered)),
        "voiced_per_10min": per10(counts.get("voiced", 0)), "buzz_per_10min": per10(counts.get("buzz", 0)),
        "addressed": share(delivered, "addressed"), "during": share(delivered, "during"),
        "server_kind": share(srv, "kind"),
        "latency": {"n": len(lat), "p50_ms": _pct(lat, 50), "p90_ms": _pct(lat, 90),
                    "first_words_p50_ms": _pct(first, 50), "from_sent_p50_ms": _pct(from_sent, 50),
                    "buzz_p50_ms": _pct(buzz_lat, 50), "values_ms": lat,
                    "llm_latency_replayed": speed == 1.0,
                    "server_stages": (sc.get("latency") or {}).get("server_stage_summary") or None},
        "label_leaks": sum(1 for n in nudges if n["label_leak"]),
        "empty_nudges": sum(1 for n in nudges if n["empty"]),
        "duplicate_nudges": sum(1 for n in nudges if n["duplicate_of_s"] is not None),
        "nudges_on_empty_turns": len(on_empty),
        "quiet_cap": {"min_gap_s": gate.min_gap_s, "voiced_gaps_s": gaps, "violations": len(gap_violations),
                      "min_voiced_gap_s": min(gaps) if gaps else None},
        "speakers": {"known": known, "phone_labels": len(labels),
                     "phone_detected": (phone.get("attribution") or {}).get("speakersDetected"),
                     "reference_stt": ref_speakers,
                     "unknown_turns": sum(1 for t in turns if t.get("speaker") == "Unknown"),
                     "self_turns": sum(1 for t in turns if t.get("is_self") is True)},
        "turns": {"sent": len(turns), "empty_text": len(empty_turns)},
        "identity": ident,
        # annotated "a coach should speak here" moments (score.py), when the fixture has them
        "moments": (lambda m: {"hits": m.get("hits"), "total": m.get("total"), "chance_hits": m.get("chance_hits"),
                               "window_s": m.get("window_s")} if m and m.get("total") else None)(sc.get("moments")),
        "tone": {"phone_labels": dict(tones.most_common()),
                 "frustration_mean": round(sum(frus) / len(frus), 1) if frus else None,
                 "frustration_max": max(frus) if frus else None,
                 "truth_emotion_seconds": {k: round(v, 1) for k, v in truth_emotions.most_common()},
                 "phone_triggers": dict(triggers)},
        "llm": {"model": llm.get("model"), "calls": hits + misses, "hits": hits, "misses": misses,
                "offline_misses": off, "errors": len(errors or [])},
        "errors": [{"t": e.get("at_s"), "reason": e.get("reason"), "answers": e.get("utterance_text")} for e in errors or []],
        "timeline": {"lanes": lanes, "wearer_label": wearer_label,
                     "phone_turns": [[round(float(t["start_time"]), 2), round(float(t["end_time"]), 2),
                                      t.get("speaker"), t.get("is_self")] for t in turns]},
        "nudge_list": nudges,
    }


def skipped_row(fx: Fixture, reason: str, status: str = "skipped") -> dict:
    return {"name": fx.name, "group": fx.group, "kind": fx.kind, "status": status, "status_reason": reason}


def run_fixture(fx: Fixture, *, cache_root: Path | None, model: str = DEFAULT_MODEL, record: bool = False,
                speed: float = 1.0, work_root: Path | None = None, keep_bundle: Path | None = None,
                env: dict[str, str] | None = None) -> dict:
    """Replay one fixture and measure it, under the production coach flags
    plus ``env``. Never raises for a fixture-level problem: the row says
    ``skipped`` / ``failed`` and why."""
    with production_env(env):
        return _run_fixture(fx, cache_root=cache_root, model=model, record=record, speed=speed,
                            work_root=work_root, keep_bundle=keep_bundle)


def _run_fixture(fx: Fixture, *, cache_root: Path | None, model: str, record: bool, speed: float,
                 work_root: Path | None, keep_bundle: Path | None) -> dict:
    from . import phone as phone_mod

    try:
        if fx.kind == "dump":
            bundle = run_dump(fx, cache_root=cache_root, model=model, record=record, speed=speed)
        else:
            if phone_mod.find_tsx() is None:
                return skipped_row(fx, "tsx not installed: the phone's on-device loop cannot run (npm install)")
            if cache_root is None:
                return skipped_row(fx, "no LLM cache directory given for recordings")
            tmp = None
            if work_root is None:
                tmp = tempfile.mkdtemp(prefix=f"scorecard-{fx.name}-")
            work = (work_root / fx.name) if work_root else Path(tmp)
            try:
                bundle = run_recording(fx, cache_root=cache_root, work=work, model=model, record=record, speed=speed)
            finally:
                if tmp:
                    shutil.rmtree(tmp, ignore_errors=True)
    except SkipFixture as exc:
        return skipped_row(fx, str(exc))
    except Exception as exc:  # noqa: BLE001 - one bad fixture never stops the card
        return skipped_row(fx, f"{type(exc).__name__}: {exc}", status="failed")
    if keep_bundle is not None:
        keep_bundle.parent.mkdir(parents=True, exist_ok=True)
        keep_bundle.write_text(json.dumps(bundle, default=str))
    return measure(bundle, group=fx.group, kind=fx.kind)


# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------

def _wilson(k: int, n: int) -> list[float] | None:
    if not n:
        return None
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def pool(rows: list[dict], label: str = "all") -> dict:
    """Pooled numbers over the rows that replayed COMPLETELY (status ok)."""
    ok = [r for r in rows if r.get("status") == "ok"]
    dur = sum(r["duration_s"] for r in ok)
    nl = [n for r in ok for n in r["nudge_list"]]
    delivered = [n for n in nl if n["channel"] in DELIVERED]
    c = Counter(n["channel"] for n in nl)
    lat = [v for r in ok for v in r["latency"]["values_ms"] if r["latency"]["llm_latency_replayed"]]
    addr = Counter(n["addressed"] for n in delivered)
    during = Counter(n["during"] for n in delivered)
    addr_known = addr["wearer"] + addr["other"]
    during_known = sum(v for k, v in during.items() if k != "unknown")
    rates = [r["nudges_per_10min"] for r in ok if r["nudges_per_10min"] is not None]
    spk = [(r["speakers"]["phone_labels"], r["speakers"]["known"]) for r in ok if r["speakers"]["known"]]
    return {
        "label": label, "fixtures": len(ok), "minutes": round(dur / 60.0, 1),
        "counts": {ch: c.get(ch, 0) for ch in CHANNELS},
        "nudges": len(delivered),
        "nudges_per_10min": round(len(delivered) / dur * 600.0, 2) if dur else None,
        "voiced_per_10min": round(c.get("voiced", 0) / dur * 600.0, 2) if dur else None,
        "buzz_per_10min": round(c.get("buzz", 0) / dur * 600.0, 2) if dur else None,
        "per_recording_rate": {"min": min(rates) if rates else None, "median": _pct(rates, 50),
                               "max": max(rates) if rates else None},
        "addressed": dict(addr), "addressed_wearer_share": round(addr["wearer"] / addr_known, 3) if addr_known else None,
        "addressed_wearer_ci95": _wilson(addr["wearer"], addr_known),
        "during": dict(during),
        "during_wearer_share": round((during["wearer"] + during["overlap"]) / during_known, 3) if during_known else None,
        "during_other_share": round(during["other"] / during_known, 3) if during_known else None,
        "during_silence_share": round(during["silence"] / during_known, 3) if during_known else None,
        "latency": {"n": len(lat), "p50_ms": _pct(lat, 50), "p90_ms": _pct(lat, 90)},
        "label_leaks": sum(r["label_leaks"] for r in ok), "empty_nudges": sum(r["empty_nudges"] for r in ok),
        "duplicate_nudges": sum(r["duplicate_nudges"] for r in ok),
        "nudges_on_empty_turns": sum(r["nudges_on_empty_turns"] for r in ok),
        "quiet_cap_violations": sum(r["quiet_cap"]["violations"] for r in ok),
        "identity": (lambda rs: {
            "fixtures": len(rs), "wearer_turns": sum(r["identity"]["wearer_turns"] for r in rs),
            "wearer_recognised": sum(r["identity"]["wearer_recognised"] for r in rs),
            "false_self": sum(r["identity"]["false_self"] for r in rs),
            "never_recognised": [r["name"] for r in rs if r["identity"]["wearer_turns"] and not r["identity"]["wearer_recognised"]],
        })([r for r in ok if r.get("identity")]),
        "moments": (lambda rs: {
            "fixtures": len(rs), "hits": sum(r["moments"]["hits"] or 0 for r in rs),
            "total": sum(r["moments"]["total"] or 0 for r in rs),
            "chance_hits": round(sum(r["moments"]["chance_hits"] or 0.0 for r in rs), 1),
        })([r for r in ok if r.get("moments")]),
        "llm_calls": sum(r["llm"]["calls"] for r in ok), "llm_errors": sum(r["llm"]["errors"] for r in ok),
        "speaker_count": {"fixtures_with_known": len(spk),
                          "exact": sum(1 for a, b in spk if a == b),
                          "over": sum(1 for a, b in spk if a > b), "under": sum(1 for a, b in spk if a < b),
                          "mean_abs_error": round(sum(abs(a - b) for a, b in spk) / len(spk), 2) if spk else None},
    }


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def assemble(rows: list[dict], *, model: str, record: bool, command: str, spend_usd: float | None = None,
             env: dict[str, str] | None = None, unfrozen: dict | None = None) -> dict:
    rows = sorted(rows, key=lambda r: (("committed", "owner", "corpus").index(r["group"])
                                       if r.get("group") in ("committed", "owner", "corpus") else 9, r["name"]))
    groups = sorted({r["group"] for r in rows if r.get("status") == "ok"})
    return {
        "schema": SCHEMA, "model": model, "mode": "record (network allowed for LLM cache misses)" if record
        else "offline (no network: cached transcripts + cached LLM replies only)",
        "git": git_sha(), "command": command, "spend_usd": spend_usd, "flag_overrides": dict(env or {}),
        "unfrozen_inbox": unfrozen or {"count": 0, "by_prefix": {}, "names": []},
        "pooled": pool(rows), "by_group": {g: pool([r for r in rows if r.get("group") == g], g) for g in groups},
        "not_in_pooled": [{"name": r["name"], "group": r.get("group"), "status": r["status"],
                           "reason": r.get("status_reason")} for r in rows if r.get("status") != "ok"],
        "fixtures": rows,
    }


def stable(card: dict) -> dict:
    """The part of a card that must be identical run to run (no wall-clock
    arrival times or latencies): what was said, on which turn, how it was routed."""
    out = []
    for r in card["fixtures"]:
        if r.get("status") not in ("ok", "incomplete"):
            out.append({"name": r["name"], "status": r["status"]})
            continue
        out.append({
            "name": r["name"], "status": r["status"], "counts": r["counts"], "llm_calls": r["llm"]["calls"],
            "label_leaks": r["label_leaks"], "duplicates": r["duplicate_nudges"],
            "lines": [[n["channel"], n["kind"], n["text"], n["answers"], n["importance"], n["addressed"]]
                      for n in r["nudge_list"]],
        })
    return {"fixtures": out}


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_E = html.escape
# Reference categorical palette (dataviz skill, slots 1-4 in fixed order), light / dark.
_CSS = """
:root{--bg:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--c-voiced:#257de0;--c-buzz:#f47230;--c-shown:#00b894;--c-positive:#f2a600;--c-wearer:#257de0;--c-other:#f47230;
--c-unknown:#9c9c9c;--c-silence:#00b894;--c-overlap:#6a4ce2;--bad:#dc3c3d;--good:#0aac23;--warn:#b97a00;--lane:#d9d9d9;--lane-w:#84b9f3}
@media (prefers-color-scheme:dark){:root{--bg:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;
--axis:#474747;--c-voiced:#338ced;--c-buzz:#e76624;--c-shown:#00a888;--c-positive:#d28e05;--c-wearer:#338ced;
--c-other:#e76624;--c-unknown:#777;--c-silence:#00a888;--c-overlap:#9887ef;--bad:#eb6263;--good:#0aac23;--warn:#fbb315;
--lane:#444;--lane-w:#1757ac}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,
"Segoe UI",Roboto,sans-serif}main{max-width:860px;margin:0 auto;padding:14px}h1{font-size:21px;margin:6px 0}
h2{font-size:17px;margin:22px 0 8px}p{margin:6px 0}.sub{color:var(--ink2);font-size:13px}
.card{background:var(--surface);border-radius:10px;padding:12px;margin:10px 0;overflow:hidden;min-width:0}
main,details,.tiles,.tile{min-width:0}html,body{overflow-x:hidden}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(138px,1fr));gap:8px}
.tile{background:var(--surface);border-radius:10px;padding:10px}.tile b{display:block;font-size:22px;font-weight:650}
.tile span{color:var(--ink2);font-size:12.5px}.bad{color:var(--bad)}.good{color:var(--good)}.warn{color:var(--warn)}
svg{display:block;width:100%;height:auto}svg text{fill:var(--ink2);font-size:11px}svg .lab{fill:var(--ink)}
details{background:var(--surface);border-radius:10px;margin:8px 0;padding:0 12px}summary{cursor:pointer;padding:10px 0;
display:flex;flex-wrap:wrap;gap:2px 8px;justify-content:space-between;align-items:baseline}summary .r{color:var(--ink2);font-size:13px;
white-space:nowrap}details[open]{padding-bottom:12px}table{border-collapse:collapse;width:100%;font-size:12.5px}
td,th{text-align:right;padding:4px 6px;border-bottom:1px solid var(--grid);vertical-align:top}
td:first-child,th:first-child{text-align:left}.scroll{overflow-x:auto}.legend{display:flex;flex-wrap:wrap;gap:4px 12px;
font-size:12.5px;color:var(--ink2);margin:6px 0}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;
margin-right:4px}select{font:inherit;padding:4px 6px;border-radius:6px;background:var(--surface);color:var(--ink);
border:1px solid var(--axis)}code{font-size:12.5px;word-break:break-all}ul{padding-left:20px;margin:6px 0}
li{margin:3px 0}.nl td{text-align:left}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
"""
_GROUPINGS = {
    "channel": ("How it was delivered", [("voiced", "voiced in the earpiece"), ("buzz", "phone buzz")]),
    "addressed": ("Whose turn it answered", [("wearer", "the wearer's own turn"), ("other", "someone else's turn"),
                                              ("unknown", "phone did not know who spoke")]),
    "during": ("Who was talking when it landed", [("wearer", "the wearer"), ("other", "someone else"),
                                                  ("overlap", "both at once"), ("silence", "nobody"),
                                                  ("unknown", "no ground truth")]),
}
_VAR = {"voiced": "voiced", "buzz": "buzz", "shown": "shown", "positive": "positive", "wearer": "wearer", "other": "other",
        "unknown": "unknown", "silence": "silence", "overlap": "overlap"}


def _fmt(v, nd=1, unit="") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}{unit}"
    return f"{v}{unit}"


def _pc(v) -> str:
    return "n/a" if v is None else f"{v * 100:.0f}%"


def _legend(keys: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:var(--c-{_VAR[k]})"></i>{_E(lab)}</span>' for k, lab in keys) + "</div>"


def _bar_chart(rows: list[dict], grouping: str, cap: float) -> str:
    """Horizontal stacked bars: delivered nudges per 10 min, per recording."""
    keys = _GROUPINGS[grouping][1]
    ok = [r for r in rows if r.get("status") in ("ok", "incomplete")]
    if not ok:
        return "<p class='sub'>No fixture replayed.</p>"
    left, right, bar_h, gap, top = 132, 34, 14, 6, 18
    width = 460
    plot = width - left - right
    vmax = max([cap * 1.1] + [r["nudges_per_10min"] or 0 for r in ok])
    step = 2 if vmax <= 14 else 5 if vmax <= 40 else 10
    height = top + len(ok) * (bar_h + gap) + 22
    x = lambda v: left + plot * v / vmax  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Nudges per 10 minutes per recording">']
    v = 0
    while v <= vmax:
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 4}" y2="{height - 20}" stroke="var(--grid)"/>'
                   f'<text x="{x(v):.1f}" y="{height - 6}" text-anchor="middle">{v}</text>')
        v += step
    out.append(f'<line x1="{x(cap):.1f}" x2="{x(cap):.1f}" y1="{top - 4}" y2="{height - 20}" stroke="var(--bad)" '
               f'stroke-dasharray="4 3"/><text x="{x(cap) + 4:.1f}" y="{top - 6}" class="lab">voiced cap {cap:g}</text>')
    for i, r in enumerate(ok):
        y = top + i * (bar_h + gap)
        name = r["name"] + (" *" if r["status"] == "incomplete" else "")
        out.append(f'<text x="{left - 6}" y="{y + bar_h - 3}" text-anchor="end" class="lab">{_E(name[:20])}</text>')
        dur = r["duration_s"] or 1
        x0 = left
        delivered = [n for n in r["nudge_list"] if n["channel"] in DELIVERED]
        for k, lab in keys:
            n = sum(1 for d in delivered if d[grouping] == k)
            if not n:
                continue
            w = plot * (n / dur * 600.0) / vmax
            out.append(f'<rect x="{x0 + 1:.1f}" y="{y}" width="{max(w - 2, 1):.1f}" height="{bar_h}" rx="3" '
                       f'fill="var(--c-{_VAR[k]})"><title>{_E(r["name"])}: {n} {_E(lab)} in {dur / 60:.1f} min '
                       f'({n / dur * 600:.1f} per 10 min)</title></rect>')
            x0 += w
        out.append(f'<text x="{x0 + 5:.1f}" y="{y + bar_h - 3}">{_fmt(r["nudges_per_10min"])}</text>')
    out.append("</svg>")
    return _legend(keys) + "".join(out)


def _timeline(r: dict) -> str:
    tl, dur = r["timeline"], max(r["duration_s"], 1.0)
    lanes = list(tl["lanes"].items())
    lanes.sort(key=lambda kv: (kv[0] != tl["wearer_label"], kv[0]))
    left, width, lane_h, top = 84, 460, 12, 26
    plot = width - left - 18
    rows_n = len(lanes) + 1
    height = top + rows_n * (lane_h + 5) + 22
    x = lambda t: left + plot * min(max(t, 0.0), dur) / dur  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Timeline of {_E(r["name"])}">']
    tick = 10 if dur <= 60 else 30 if dur <= 200 else 60
    t = 0
    while t <= dur:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 2}" y2="{height - 18}" stroke="var(--grid)"/>'
                   f'<text x="{x(t):.1f}" y="{height - 5}" text-anchor="middle">{int(t // 60)}:{int(t % 60):02d}</text>')
        t += tick
    for i, (label, spans) in enumerate(lanes):
        y = top + i * (lane_h + 5)
        is_w = label == tl["wearer_label"]
        out.append(f'<text x="{left - 6}" y="{y + lane_h - 2}" text-anchor="end" class="lab">'
                   f'{_E(("★ " if is_w else "") + str(label))[:13]}</text>')
        for a, b in spans:
            out.append(f'<rect x="{x(a):.1f}" y="{y}" width="{max(x(b) - x(a), 1):.1f}" height="{lane_h}" rx="2" '
                       f'fill="var(--{"lane-w" if is_w else "lane"})"/>')
    y = top + len(lanes) * (lane_h + 5)
    out.append(f'<text x="{left - 6}" y="{y + lane_h - 2}" text-anchor="end">phone turns</text>')
    for a, b, spk, is_self in tl["phone_turns"]:
        col = "c-wearer" if is_self is True else "c-other" if is_self is False else "c-unknown"
        out.append(f'<rect x="{x(a):.1f}" y="{y + 3}" width="{max(x(b) - x(a), 1):.1f}" height="{lane_h - 6}" rx="2" '
                   f'fill="var(--{col})" opacity=".75"><title>{_E(str(spk))} '
                   f'({"phone says wearer" if is_self is True else "phone says not wearer" if is_self is False else "phone undecided"})'
                   f'</title></rect>')
    for n in r["nudge_list"]:
        cx = x(n["t"])
        col = f'var(--c-{_VAR[n["channel"]]})'
        tip = _E(f'{n["t"]:.1f}s {n["channel"]}: {n["text"]}')
        if n["channel"] in DELIVERED:
            out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="14" y2="{height - 18}" stroke="{col}" stroke-width="2"/>')
        if n["channel"] == "voiced":
            out.append(f'<circle cx="{cx:.1f}" cy="9" r="6" fill="{col}" stroke="var(--surface)" stroke-width="2"><title>{tip}</title></circle>')
        elif n["channel"] == "buzz":
            out.append(f'<rect x="{cx - 5:.1f}" y="4" width="10" height="10" fill="{col}" stroke="var(--surface)" '
                       f'stroke-width="2" transform="rotate(45 {cx:.1f} 9)"><title>{tip}</title></rect>')
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="9" r="4" fill="none" stroke="{col}" stroke-width="2"><title>{tip}</title></circle>')
    out.append("</svg>")
    return "".join(out)


def _fixture_block(r: dict) -> str:
    if r.get("status") not in ("ok", "incomplete"):
        return ""
    flags = []
    if r["status"] == "incomplete":
        flags.append('<span class="warn">incomplete</span>')
    if r["label_leaks"]:
        flags.append(f'<span class="bad">{r["label_leaks"]} label leak</span>')
    if r["quiet_cap"]["violations"]:
        flags.append('<span class="bad">cap broken</span>')
    sp = r["speakers"]
    rows = "".join(
        f'<tr><td>{int(n["t"] // 60)}:{n["t"] % 60:04.1f}</td><td><span class="dot" style="background:var(--c-{_VAR[n["channel"]]})">'
        f'</span>{n["channel"]}</td><td>{_E(n["text"])}'
        + (' <span class="bad">[label leak]</span>' if n["label_leak"] else "")
        + (f' <span class="warn">[repeat of {n["duplicate_of_s"]:.0f}s]</span>' if n["duplicate_of_s"] is not None else "")
        + f'</td><td>{_E((n["answers"] or "")[:90])}</td><td>{n["addressed"]}</td><td>{n["during"]}</td>'
        f'<td>{_fmt(n["importance"])}</td><td>{_fmt(n["latency_ms"], 0)}</td></tr>'
        for n in r["nudge_list"])
    tone = ", ".join(f"{k} {v}" for k, v in list(r["tone"]["phone_labels"].items())[:5]) or "n/a"
    emo = ", ".join(f"{k} {v:.0f}s" for k, v in list(r["tone"]["truth_emotion_seconds"].items())[:5])
    body = [
        f'<p class="sub">{r["group"]} fixture, {r["duration_s"] / 60:.1f} min, mode {r["mode"]}, '
        f'truth: {_E(str(r["truth_source"] or "none"))}'
        + ("" if r.get("wearer_known") else " (who the wearer is is NOT known for this recording: "
           "whose-turn uses the phone's own guess, who-was-talking is unknown)") + ". "
        f'Speakers: phone used {sp["phone_labels"]} voice labels (known: {_fmt(sp["known"])}); '
        f'{sp["unknown_turns"]} of {r["turns"]["sent"]} turns unattributed, {sp["self_turns"]} marked as the wearer. '
        + (f'Against the truth: the phone recognised the wearer on {r["identity"]["wearer_recognised"]} of '
           f'{r["identity"]["wearer_turns"]} wearer turns (first at {_fmt(r["identity"]["first_recognised_s"])} s) and '
           f'called someone else the wearer {r["identity"]["false_self"]} time(s). ' if r.get("identity") else "")
        + (f'Annotated coach moments that got a nudge in time: {r["moments"]["hits"]} of {r["moments"]["total"]}. '
           if r.get("moments") else "")
        + f'Coach LLM calls: {r["llm"]["calls"]} ({r["llm"]["offline_misses"]} without a cached reply). '
        f'Phone tone labels: {_E(tone)}.' + (f' Annotated emotion: {_E(emo)}.' if emo else "")
        + ("" if r.get("phone_half_replayed", True) else " Server half only: this committed fixture is a frozen phone "
           "turn stream, so phone buzzes are not replayed here.") + "</p>",
        _legend([("voiced", "voiced line (circle)"), ("buzz", "buzz (diamond)"), ("shown", "shown only (ring)"),
                 ("wearer", "phone: wearer"), ("other", "phone: not wearer"), ("unknown", "phone: undecided")]),
        _timeline(r),
    ]
    st = r["latency"].get("server_stages") or {}
    if st and r["latency"]["llm_latency_replayed"]:
        parts = [f'{k.replace("_", " ")} {v["p50"]:.0f}' for k, v in st.items() if isinstance(v, dict) and v.get("p50") is not None]
        body.append(f'<p class="sub">Latency, median ms: speech end to line {_fmt(r["latency"]["p50_ms"], 0)} '
                    f'(first words {_fmt(r["latency"]["first_words_p50_ms"], 0)}, from the phone sending the turn '
                    f'{_fmt(r["latency"]["from_sent_p50_ms"], 0)}); phone buzz {_fmt(r["latency"]["buzz_p50_ms"], 0)}. '
                    f'Server stages: {_E(", ".join(parts))}. The model time is the recorded reply time, replayed.</p>')
    if r.get("status_reason"):
        body.append(f'<p class="warn">{_E(r["status_reason"])}</p>')
    if rows:
        body.append('<div class="scroll"><table class="nl"><tr><th>at</th><th>how</th><th>coach said</th><th>answering</th>'
                    f'<th>whose turn</th><th>landed during</th><th>imp.</th><th>ms</th></tr>{rows}</table></div>')
    else:
        body.append('<p class="sub">No nudge of any kind in this recording.</p>')
    right = f'{r["counts"]["voiced"]} voiced, {r["counts"]["buzz"]} buzz, {_fmt(r["nudges_per_10min"])}/10 min'
    return (f'<details><summary><span><b>{_E(r["name"])}</b> {" ".join(flags)}</span><span class="r">{right}</span>'
            f'</summary>{"".join(body)}</details>')


def _unfrozen_block(u: dict) -> str:
    if not u.get("count"):
        return ""
    kinds = ", ".join(f"{n} {_E(k)}" for k, n in u["by_prefix"].items())
    return (f'<details><summary><span><b>{u["count"]} inbox recordings were not replayed</b></span><span class="r">not frozen</span>'
            f'</summary><p class="sub">They sit in the inbox but were never frozen as an offline fixture (audio + cached '
            f'transcript + phone script in one folder), so they cannot be replayed without network. By name prefix: {kinds}. '
            f'Freeze one with <code>python scripts/recording_replay.py tmp/recordings/inbox/NAME</code>.</p>'
            f'<p class="sub">{_E(", ".join(u["names"]))}</p></details>')


def render_html(card: dict, *, findings_html: str = "", title: str = "Coach scorecard") -> str:
    p = card["pooled"]
    rows = card["fixtures"]
    cap = 600.0 / next((r["quiet_cap"]["min_gap_s"] for r in rows if r.get("quiet_cap")), 60.0)

    def tile(value: str, label: str, cls: str = "") -> str:
        return f'<div class="tile"><b class="{cls}">{value}</b><span>{label}</span></div>'

    zero = lambda n: "good" if n == 0 else "bad"  # noqa: E731
    tiles = "".join([
        tile(f'{p["fixtures"]}', f'recordings replayed completely ({p["minutes"]} min)'),
        tile(_fmt(p["nudges_per_10min"]), f'nudges per 10 min ({p["counts"]["voiced"]} voiced + {p["counts"]["buzz"]} buzz)'),
        tile(_pc(p["addressed_wearer_share"]), "of nudges answered the wearer's own turn"),
        tile(_pc(p["during_wearer_share"]), "landed while the wearer was talking"),
        tile(_pc(p["during_other_share"]), "landed while someone else was talking"),
        tile(f'{p["moments"]["hits"]} of {p["moments"]["total"]}',
             f'annotated coach moments got a nudge in time (chance alone: {p["moments"]["chance_hits"]})'),
        tile(_fmt(p["latency"]["p50_ms"], 0, " ms"), f'median speech-end to line (n={p["latency"]["n"]})'),
        tile(str(p["label_leaks"]), "label leaks (\"Speaker B\" said aloud)", zero(p["label_leaks"])),
        tile(str(p["empty_nudges"] + p["duplicate_nudges"]), "empty or repeated lines", zero(p["empty_nudges"] + p["duplicate_nudges"])),
        tile(str(p["quiet_cap_violations"]), "quiet-coach cap breaks", zero(p["quiet_cap_violations"])),
    ])
    charts = "".join(f'<div class="g" data-g="{g}"{"" if g == "channel" else " hidden"}>{_bar_chart(rows, g, cap)}</div>'
                     for g in _GROUPINGS)
    options = "".join(f'<option value="{g}">{_E(lab)}</option>' for g, (lab, _) in _GROUPINGS.items())
    skipped = "".join(f'<li><b>{_E(s["name"])}</b> ({s["status"]}): {_E(str(s["reason"]))}</li>' for s in card["not_in_pooled"])
    table = "".join(
        f'<tr><td>{_E(r["name"])}</td><td>{r["status"]}</td>'
        + (f'<td>{r["duration_s"] / 60:.1f}</td><td>{r["counts"]["voiced"]}</td><td>{r["counts"]["buzz"]}</td>'
           f'<td>{r["counts"]["shown"]}</td><td>{_fmt(r["nudges_per_10min"])}</td>'
           f'<td>{r["addressed"].get("wearer", 0)}/{r["addressed"]["n"]}</td>'
           f'<td>{r["during"].get("wearer", 0) + r["during"].get("overlap", 0)}/{r["during"].get("other", 0)}/{r["during"].get("silence", 0)}</td>'
           f'<td>{_fmt(r["latency"]["p50_ms"], 0)}</td><td>{r["label_leaks"]}</td>'
           f'<td>{r["empty_nudges"]}/{r["duplicate_nudges"]}</td>'
           f'<td>{r["speakers"]["phone_labels"]} / {_fmt(r["speakers"]["known"])}</td>'
           f'<td>{r["llm"]["calls"]} ({r["llm"]["offline_misses"]})</td>'
           if r.get("status") in ("ok", "incomplete") else '<td colspan="12"></td>')
        + "</tr>" for r in rows)
    groups = "".join(
        f'<tr><td>{_E(g)}</td><td>{v["fixtures"]}</td><td>{v["minutes"]}</td><td>{v["counts"]["voiced"]}</td>'
        f'<td>{v["counts"]["buzz"]}</td><td>{v["counts"]["shown"]}</td><td>{_fmt(v["nudges_per_10min"])}</td>'
        f'<td>{_pc(v["addressed_wearer_share"])}</td><td>{_pc(v["during_wearer_share"])}</td>'
        f'<td>{_fmt(v["latency"]["p50_ms"], 0)}</td></tr>' for g, v in {**card["by_group"], "ALL": p}.items())
    sc = p["speaker_count"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_E(title)}</title><style>{_CSS}</style></head><body><main>
<h1>{_E(title)}</h1>
<p class="sub">What the live coach does today on recorded files. Code {_E(str(card["git"]))}, coach model
{_E(card["model"])}, {_E(card["mode"])}. Coach flags: {_E(", ".join(f"{k}={v}" for k, v in (card.get("flag_overrides") or {}).items()) or "production defaults")}. Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}.</p>
{findings_html}
<h2>Pooled result</h2>
<div class="tiles">{tiles}</div>
<p class="sub">A nudge = a coach line voiced in the earpiece or a phone alert buzz. Lines the coach wrote but did not voice
({p["counts"]["shown"]} shown dimmed in the feed) and positive buzzes ({p["counts"]["positive"]}) are not counted as nudges.
Only recordings that replayed completely are pooled. Speaker count: of {sc["fixtures_with_known"]} recordings with a known
head count the phone used the right number of voice labels in {sc["exact"]}, too many in {sc["over"]}, too few in {sc["under"]}.</p>
<div class="card"><p><label>Nudges per 10 minutes, per recording. Colour shows:
<select onchange="document.querySelectorAll('.g').forEach(e=>e.hidden=e.dataset.g!==this.value)">{options}</select></label></p>
{charts}<p class="sub">Dashed line: the most voiced lines the quiet-coach gap allows ({cap:g} per 10 min). * = incomplete replay
(lower bound). Hover or tap a bar for the count.</p></div>
<div class="scroll card"><table><tr><th>group</th><th>recordings</th><th>min</th><th>voiced</th><th>buzz</th><th>shown only</th>
<th>nudges /10 min</th><th>answered wearer</th><th>during wearer speech</th><th>p50 ms</th></tr>{groups}</table></div>
<h2>Not in the pooled numbers ({len(card["not_in_pooled"])})</h2>
<div class="card"><ul>{skipped or "<li>Nothing was skipped.</li>"}</ul></div>
{_unfrozen_block(card.get("unfrozen_inbox") or {})}
<h2>Each recording</h2>
<p class="sub">Open one for its timeline (bars: who really spoke, ★ = the wearer; lower lane: the phone's turns and its guess at who;
markers: nudges) and every line the coach produced.</p>
{"".join(_fixture_block(r) for r in rows)}
<details><summary><b>Full table</b><span class="r">{len(rows)} fixtures</span></summary><div class="scroll"><table>
<tr><th>recording</th><th>status</th><th>min</th><th>voiced</th><th>buzz</th><th>shown</th><th>/10 min</th><th>answered wearer</th>
<th>during wearer/other/silence</th><th>p50 ms</th><th>leaks</th><th>empty/repeat</th><th>voices phone/known</th>
<th>LLM calls (uncached)</th></tr>{table}</table></div></details>
<p class="sub">Re-run: <code>{_E(card["command"])}</code></p>
</main></body></html>"""

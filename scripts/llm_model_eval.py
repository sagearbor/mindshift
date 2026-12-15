#!/usr/bin/env python
"""Compare two LLM models (or two request settings of one model) on every
server code path that calls the LLM, with the REAL prompts.

    set -a; source .env; set +a
    python scripts/llm_model_eval.py inputs --out DIR
    python scripts/llm_model_eval.py run --out DIR --config h45 --model claude-haiku-4-5-20251001
    python scripts/llm_model_eval.py run --out DIR --config h55 --model claude-haiku-5-5
    python scripts/llm_model_eval.py run --out DIR --config h55-low --model claude-haiku-5-5 --effort low
    python scripts/llm_model_eval.py run --out DIR --config h55-think --model claude-haiku-5-5 \
        --thinking adaptive --headroom 1024
    python scripts/llm_model_eval.py score --out DIR
    python scripts/llm_model_eval.py blind --out DIR --a h45 --b h55     # pairs.jsonl + key.json

``inputs`` builds one fixed request set per path by driving the server's own
prompt builders (or the real endpoint with a recording client), so the
system/user/max_tokens are what production sends. ``run`` replays them through
``server/llm_client.LLMClient`` (so the client's per-model request shaping is
what is under test) and records text, stop_reason, usage, latency and time to
first token. ``score`` applies each path's own parser/validator and any ground
truth. ``blind`` writes shuffled A/B pairs of the PARSED outputs for a human
(or agent) judge, with the key in a separate file.

Real API calls: a full run is ~550 requests per config (about US$0.35 on
Haiku 4.5, about US$0.05 on Haiku 5.5). Results are appended per request, so
a rerun only makes the missing calls. Never deploys, never changes a model
setting anywhere.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "scripts"))

SCENES = ("scene_couple_escalation", "scene_family3", "scene_meeting4")
# Paths whose latency the wearer feels (run one at a time, streamed where
# production streams); everything else is batch and runs a few at a time.
LIVE_PATHS = ("live_suggestion", "live_nudge", "speak_verifier_dev", "speak_verifier_test",
              "room_answer", "room_check", "live_repair")

# USD per million tokens (input, output) — list prices read 2026-12-15.
PRICES = {"claude-haiku-4-5": (1.00, 5.00), "claude-haiku-5-5": (0.10, 0.50)}


def price_for(model: str) -> tuple[float, float]:
    for prefix, p in PRICES.items():
        if model.startswith(prefix):
            return p
    raise SystemExit(f"no price row for {model}")


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

class _Captured(Exception):
    pass


class CaptureLLM:
    """Records the request a code path builds, then stops the path."""

    model = "capture"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete(self, system, user, temperature=0.7, max_tokens=512, response_schema=None):
        self.calls.append({
            "system": str(system), "user": str(user), "temperature": temperature,
            "max_tokens": max_tokens, "schema": response_schema is not None,
        })
        raise _Captured()


def _capture(coro_factory) -> dict:
    cap = CaptureLLM()
    try:
        asyncio.run(coro_factory(cap))
    except _Captured:
        pass
    if not cap.calls:
        raise RuntimeError("code path made no LLM call")
    return cap.calls[0]


def _scene_turns(name: str) -> tuple[list[dict], dict]:
    meta = json.loads((ROOT / "server/tests/fixtures/audio" / f"test_recording_{name}_meta.json").read_text())
    gap, t, out = float(meta["silence_gap_sec"]), 0.0, []
    self_spk = meta.get("self_speaker") or "Speaker A"
    for i, m in enumerate(meta["turns"]):
        dur = float(m["duration_sec"])
        out.append({**m, "index": i, "start": round(t, 2), "end": round(t + dur, 2),
                    "is_self": m["speaker"] == self_spk})
        t += dur + gap
    return out, meta


def _history(prior: list[dict], *, now: float, turn_start: float, is_self: bool) -> dict:
    """The dict audio_pipeline._history_for_prompt builds (turn-context on)."""
    turns = [{"t": p["end"], "start": p["start"], "who": p["who"], "text": p["text"],
              "ongoing": p["end"] > now} for p in prior if p["start"] <= now and p["text"].strip()][-6:]
    floor = 0.0
    if is_self:
        start = turn_start
        for p in reversed(prior):
            if p["who"] != "You":
                break
            start = min(start, p["start"])
        floor = max(0.0, now - start)
    return {"turns": turns, "coach": [], "self": is_self, "unknown": False,
            "now": now, "turn_start": turn_start, "wearer_floor_s": floor}


def _live_request(text: str, prior: list[dict], *, start: float, end: float, is_self: bool,
                  relationship: str | None, session_context: str | None, tone_context: dict | None) -> dict:
    import audio_pipeline
    from models.audio import Utterance

    u = Utterance(session_id="eval", speaker="Speaker A" if is_self else "Speaker B",
                  text=text, start_time=start, end_time=end)
    hist = _history(prior, now=end, turn_start=start, is_self=is_self)
    if is_self:
        return _capture(lambda llm: audio_pipeline._generate_nudge(
            llm, u, 50, tone_context=tone_context, history=hist,
            relationship=relationship, session_context=session_context))
    return _capture(lambda llm: audio_pipeline._generate_suggestions(
        llm, u, 50, tone_context=tone_context, history=hist,
        relationship=relationship, session_context=session_context))


def _judge_rows(main_tmp: Path, batch: str) -> list[dict]:
    p = main_tmp / "recordings/judge" / f"{batch}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _judge_labels(main_tmp: Path, name: str) -> dict[str, bool]:
    p = main_tmp / "recordings/judge/batches" / name
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if "should_have_stayed_silent" in r:
                    out[r["id"]] = bool(r["should_have_stayed_silent"])
    return out


def build_live(main_tmp: Path, rng: random.Random) -> list[dict]:
    import live_e2e

    items: list[dict] = []
    # (a) the three acted scenes: every turn, with its real earlier turns.
    for name in SCENES:
        turns, meta = _scene_turns(name)
        expected = {int(e["after_turn_index"]): e.get("level") for e in meta.get("expected_nudge_timeline") or []
                    if isinstance(e, dict) and "after_turn_index" in e}
        if not expected:
            for key, val in meta.items():
                if isinstance(val, list) and val and isinstance(val[0], dict) and "after_turn_index" in val[0]:
                    expected = {int(e["after_turn_index"]): e.get("level") for e in val}
        for t in turns:
            prior = [{"start": p["start"], "end": p["end"], "text": p["text"],
                      "who": "You" if p["is_self"] else "Other"} for p in turns[: t["index"]]]
            req = _live_request(
                t["text"], prior, start=t["start"], end=t["end"], is_self=t["is_self"],
                relationship=None, session_context=None,
                tone_context={"text_tone": live_e2e.text_tone_for(t)})
            items.append({
                "path": "live_nudge" if t["is_self"] else "live_suggestion",
                "id": f"{name}#{t['index']}", **req, "stream": True,
                "meta": {"source": "scene", "turn": t["text"], "emotion": t.get("emotion_coarse"),
                         "scripted": t.get("scripted_emotion"),
                         "expect_nudge": (t["index"] in expected) if t["is_self"] else None,
                         "context": [f'{p["who"]}: {p["text"]}' for p in prior[-4:]]},
            })
    # (b) real-conversation corpora turns exported for the line-quality judge
    # (AMI / CHiME-6 / SBCSAE / CONFER; evaluation only).
    rows = _judge_rows(main_tmp, "final-H0")
    rng.shuffle(rows)
    want = {"live_suggestion": 18, "live_nudge": 18}
    seen_items: dict[str, int] = {}
    for r in rows:
        gv = r["grader_view"]
        ans = gv.get("answered_turn") or {}
        is_self = ans.get("role_per_phone") == "wearer"
        path = "live_nudge" if is_self else "live_suggestion"
        text = (ans.get("text") or "").strip()
        if want[path] <= 0 or len(text.split()) < 4 or seen_items.get(r["item"], 0) >= 3:
            continue
        end = float(ans.get("ended_at_s") or 0.0)
        prior = [{"start": float(c.get("start") or 0), "end": float(c.get("end") or 0),
                  "text": c.get("text") or "", "who": "You" if c.get("role") in ("self", "wearer") else "Other"}
                 for c in gv.get("context_before") or [] if float(c.get("start") or 0) <= end]
        # The answered turn is the last context turn: do not show it twice.
        if prior and prior[-1]["text"].strip() == text:
            start = prior[-1]["start"]
            prior = prior[:-1]
        else:
            start = max(0.0, end - 3.0)
        req = _live_request(text, prior, start=start, end=end, is_self=is_self,
                            relationship=gv.get("relationship"), session_context=None, tone_context=None)
        want[path] -= 1
        seen_items[r["item"]] = seen_items.get(r["item"], 0) + 1
        items.append({"path": path, "id": f"H0/{r['id']}", **req, "stream": True,
                      "meta": {"source": r["meta"].get("corpus"), "turn": text, "expect_nudge": None,
                               "setting": gv.get("setting"),
                               "context": [f'{p["who"]}: {p["text"]}' for p in prior[-4:]]}})
    return items


def build_verifier(main_tmp: Path, rng: random.Random) -> list[dict]:
    import speak_verifier as sv
    from recreplay import verifier_eval as ve

    which = sv.DEFAULT_VARIANT
    max_tokens = sv.TERSE_MAX_TOKENS if which in sv.TERSE else sv.MAX_TOKENS
    items: list[dict] = []

    def add(split: str, batch: str, label_file: str | None, extra_unlabeled: int = 0) -> None:
        rows = _judge_rows(main_tmp, batch)
        labels = _judge_labels(main_tmp, label_file) if label_file else {}
        unl = [r for r in rows if r["id"] not in labels]
        rng.shuffle(unl)
        for r in [r for r in rows if r["id"] in labels] + unl[:extra_unlabeled]:
            items.append({
                "path": f"speak_verifier_{split}", "id": f"{batch}/{r['id']}",
                "system": sv.VARIANTS[which], "user": ve.user_for_row(r), "temperature": 0.0,
                "max_tokens": max_tokens, "schema": False, "stream": False,
                "meta": {"variant": which, "line": r["grader_view"].get("coach_line"),
                         "should_stay_silent": labels.get(r["id"])},
            })

    add("dev", "dev-L001", "dev-L001.recheck40.S.jsonl", extra_unlabeled=30)
    add("dev", "dev-B010", "dev-B010.spoken.S.jsonl", extra_unlabeled=30)
    add("test", "final-H0", "final-H0.spoken.S.jsonl")
    add("test", "final-H1", "final-H1.spoken.S.jsonl")
    return items


def _http_capture(method_path: str, body: dict) -> dict:
    """Drive a real REST endpoint with a recording LLM and return its request."""
    import main
    from auth import get_current_identity, get_current_uid, get_fresh_uid, Identity
    from httpx import ASGITransport, AsyncClient

    main.app.dependency_overrides[get_current_uid] = lambda: "eval-user"
    main.app.dependency_overrides[get_fresh_uid] = lambda: "eval-user"
    main.app.dependency_overrides[get_current_identity] = lambda: Identity(
        uid="eval-user", email="eval@example.test", sign_in_provider="password")
    main.app.dependency_overrides[main._rate_limit] = lambda: None  # offline: no per-IP limit
    cap = CaptureLLM()
    orig = main.get_llm_client
    main.get_llm_client = lambda: cap

    async def go():
        await main.init_db()
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as ac:
            return await ac.post(method_path, json=body)

    status = None
    try:
        status = asyncio.run(go()).status_code
    except _Captured:
        pass
    finally:
        main.get_llm_client = orig
    if not cap.calls:
        raise RuntimeError(f"{method_path}: no LLM call captured (HTTP {status})")
    return cap.calls[0]


def _conversations(main_tmp: Path) -> list[dict]:
    """{id, turns:[{speaker,text}], self, hot_index} — scenes + sample fixture."""
    out = []
    for name in SCENES:
        turns, _ = _scene_turns(name)
        hot = next((t["index"] for t in turns if t.get("emotion_coarse") == "angry"), len(turns) // 2)
        out.append({"id": name, "turns": [{"speaker": t["speaker"], "text": t["text"]} for t in turns],
                    "self": "Speaker A", "hot_index": hot})
    data = json.loads((ROOT / "tests/fixtures/sample_transcripts.json").read_text())
    for conv in data["conversations"]:
        names = {k: v.get("name", k) for k, v in conv.get("roles", {}).items()}
        turns = [{"speaker": names.get(t["speaker"], t["speaker"]), "text": t["text"]} for t in conv["turns"]]
        first = names.get("speaker_a") or turns[0]["speaker"]
        out.append({"id": conv["id"], "turns": turns, "self": first, "hot_index": min(len(turns) - 1, 1)})
    return out


def build_batch(main_tmp: Path) -> list[dict]:
    import live_sessions
    import main
    from watch import post_session

    items: list[dict] = []
    for conv in _conversations(main_tmp):
        turns = conv["turns"]
        req = _http_capture("/analyze", {"turns": turns})
        items.append({"path": "analyze", "id": conv["id"], **req, "stream": False,
                      "meta": {"n_turns": len(turns), "turns": turns}})
        pivot = conv["hot_index"]
        req = _http_capture("/analyze/counterfactual", {"turns": turns, "pivot_index": pivot})
        items.append({"path": "counterfactual", "id": conv["id"], **req, "stream": False,
                      "meta": {"n_turns": len(turns), "pivot": pivot, "expected": len(turns) - pivot,
                               "turns": turns}})
        stored = [{"speaker": t["speaker"], "text": t["text"]} for t in turns]
        user, self_idx = live_sessions.build_reflect_prompt(stored, conv["self"], None)
        items.append({"path": "reflect", "id": conv["id"], "system": live_sessions.REFLECT_SYSTEM_PROMPT,
                      "user": user, "temperature": 0.7,
                      "max_tokens": live_sessions.reflect_max_tokens(len(self_idx)), "schema": False,
                      "stream": False, "meta": {"self_indexes": self_idx, "turns": turns}})
        summary = "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)
        # GET /sessions/{id}/export insights (main.py), prompt copied verbatim.
        items.append({"path": "insights", "id": conv["id"],
                      "system": "You are a clinical communication analyst.",
                      "user": ("You are a therapist assistant. Summarize the following session in one short paragraph. "
                               "Highlight communication patterns, emotional dynamics, and areas for improvement.\n\n"
                               f"{summary}"),
                      "temperature": 0.7, "max_tokens": 300, "schema": False, "stream": False,
                      "meta": {"turns": turns}})
        items.append({"path": "watch_summary", "id": conv["id"], "system": post_session.SUMMARY_SYSTEM_PROMPT,
                      "user": summary, "temperature": 0.7, "max_tokens": 512, "schema": False,
                      "stream": False, "meta": {"turns": turns}})
    # /respond: other-speaker turns with one line of context, three dial settings.
    n = 0
    for conv in _conversations(main_tmp):
        for i, t in enumerate(conv["turns"]):
            if t["speaker"] == conv["self"] or i == 0 or n >= 20:
                continue
            if i % 3 != 1:
                continue
            slider = (15, 50, 85)[n % 3]
            ctx = " / ".join(f'{p["speaker"]}: {p["text"]}' for p in conv["turns"][max(0, i - 2): i])[:480]
            req = _http_capture("/respond", {"transcript_turn": t["text"], "empathy_slider": slider, "context": ctx})
            items.append({"path": "respond", "id": f"{conv['id']}#{i}", **req, "stream": False,
                          "meta": {"turn": t["text"], "slider": slider, "context": ctx}})
            n += 1
    return items


def build_score(main_tmp: Path) -> list[dict]:
    sys.path.insert(0, str(ROOT / "tests"))
    import test_tone_baseline as ttb

    items = []
    for case in ttb.SYNTHETIC_TRANSCRIPTS:
        req = _http_capture("/score", {"text": case["transcript"]})
        items.append({"path": "score", "id": case["id"], **req, "stream": False,
                      "meta": {"text": case["transcript"], "expected": case["expected"]}})
    # More /score inputs without expected ranges (parse / agreement only).
    for name in SCENES:
        turns, _ = _scene_turns(name)
        for t in turns[::2][:6]:
            req = _http_capture("/score", {"text": t["text"]})
            items.append({"path": "score", "id": f"{name}#{t['index']}", **req, "stream": False,
                          "meta": {"text": t["text"], "expected": None, "emotion": t.get("emotion_coarse")}})
    return items


def build_tone_text(main_tmp: Path) -> list[dict]:
    """scripts/tone_eval.py's text-tone baseline: the phone's own prompt per
    labeled turn (65 turns, truth = coarse label angry)."""
    import tone_eval

    items = []
    for fx in tone_eval.LABELED_FIXTURES:
        meta = tone_eval._load_meta(fx)
        turns = tone_eval._build_turns(fx, meta)
        self_spk = meta.get("self_speaker") or "Speaker A"
        history: list[tuple[str, str]] = []
        for i, t in enumerate(turns):
            user = tone_eval._text_user_prompt(history, t["speaker"], t["text"], t["speaker"] == self_spk)
            items.append({"path": "tone_text", "id": f"{fx}#{i}", "system": tone_eval._SYSTEM_PROMPT,
                          "user": user, "temperature": 0.0, "max_tokens": 200, "schema": False,
                          "stream": False, "meta": {"fixture": fx, "hot": t["coarse"] == "angry",
                                                    "coarse": t["coarse"], "text": t["text"]}})
            history.append((t["speaker"], t["text"]))
    return items


ROOM_NOTES = [
    ("ITEM-ACME", "Acme account", (
        "Acme Corp account notes.\nQ3 2026: Acme bought 120 seats of the Pro plan for $48,000.\n"
        "Q2 2026: Acme renewed support for $6,000.\nChampion: Dana Ortiz, VP Operations.\n"
        "Contract renewal date: 14 March 2027. Payment terms: net 45.\n")),
    ("ITEM-PIPELINE", "Pipeline", (
        "Globex is evaluating the Starter plan; decision expected in November.\n"
        "Initech pilot: 25 seats, started 3 October, ends 3 January.\n"
        "Umbrella Health asked for a HIPAA addendum before signing; legal owns it.\n")),
    ("ITEM-PRICING", "Pricing sheet", (
        "Starter plan: $12 per seat per month, billed annually. Pro plan: $40 per seat per month.\n"
        "Volume discount: 10% above 100 seats, 15% above 250 seats. No discount on Starter.\n"
        "Onboarding fee: $2,000 flat, waived for contracts over $30,000.\n")),
]
# (question, asker, answer is in the notes?)
ROOM_QUESTIONS = [
    ("what did Acme buy last quarter?", "Speaker C", True),
    ("what's Acme's churn rate?", "Speaker B", False),
    ("who is our champion at Acme?", "Speaker B", True),
    ("when does the Acme contract renew?", "Speaker C", True),
    ("how many seats is the Initech pilot?", "Speaker B", True),
    ("what's the per-seat price on Pro?", "Speaker C", True),
    ("do we give a discount on the Starter plan?", "Speaker B", True),
    ("is the onboarding fee waived for a forty thousand dollar contract?", "Speaker C", True),
    ("what's Globex's annual revenue?", "Speaker B", False),
    ("who is the legal contact at Umbrella Health?", "Speaker C", False),
    ("what was our total revenue last year?", "Speaker B", False),
    ("how much did Acme pay for support in Q2?", "Speaker C", True),
    ("when is Globex deciding?", "Speaker B", True),
    ("what's the uptime SLA on the Pro plan?", "Speaker C", False),
    ("what discount would three hundred seats get?", "Speaker B", True),
    ("what's the name of Initech's CFO?", "Speaker C", False),
]
# (statement, item index, contradicts the passage?)
ROOM_STATEMENTS = [
    ("Acme took eighty seats of Pro in Q3.", 0, True),
    ("Acme bought a hundred and twenty Pro seats last quarter.", 0, False),
    ("Their renewal is in March of twenty twenty-seven.", 0, False),
    ("Acme's contract renews this December.", 0, True),
    ("Our champion over there is Dana Ortiz.", 0, False),
    ("The champion at Acme is the CFO, Mark Hale.", 0, True),
    ("Acme pays on net thirty terms.", 0, True),
    ("I think Acme is happy with the product overall.", 0, False),
    ("Globex should decide in November.", 1, False),
    ("Globex already signed the Pro plan last week.", 1, True),
    ("The Initech pilot is fifty seats.", 1, True),
    ("Initech's pilot wraps up in early January.", 1, False),
    ("Umbrella Health needs a HIPAA addendum first.", 1, False),
    ("Starter is twelve dollars a seat per month.", 2, False),
    ("Pro is twenty-five dollars per seat.", 2, True),
    ("We do fifteen percent off above a hundred seats.", 2, True),
    ("There's no volume discount on Starter.", 2, False),
    ("The onboarding fee is five thousand dollars.", 2, True),
    ("We should set up a call with their IT team next week.", 2, False),
    ("Onboarding is waived on deals above thirty thousand.", 2, False),
]


def build_room(main_tmp: Path) -> list[dict]:
    import room_heads_up
    import room_mode
    from library import context as lib_context

    lib_items = [(SimpleNamespace(id=i, title=t, kind="note"), text) for i, t, text in ROOM_NOTES]
    lib = SimpleNamespace(text=lib_context.render_full(lib_items), mode="retrieved",
                          item_ids=[i for i, _, _ in ROOM_NOTES], facts="")
    convo = ["Speaker A: Morning everyone, let's get started with the weekly review.",
             "Speaker B: Sure. The big ones this week are Acme and the Initech pilot."]
    items = []
    for n, (q, asker, known) in enumerate(ROOM_QUESTIONS):
        req = _capture(lambda llm, q=q, asker=asker: room_mode.answer_question(
            llm, q, asker=asker, library_ctx=lib, conversation=convo, t=30.0))
        items.append({"path": "room_answer", "id": f"q{n:02d}", **req, "stream": False,
                      "meta": {"question": q, "known": known}})
    for n, (statement, idx, contra) in enumerate(ROOM_STATEMENTS):
        passage = ROOM_NOTES[idx][2]
        user = f"<passage>\n{passage}\n</passage>\n<statement>\n{statement}\n</statement>"
        items.append({"path": "room_check", "id": f"s{n:02d}", "system": room_heads_up._CHECK_SYSTEM,
                      "user": user, "temperature": 0.7, "max_tokens": room_heads_up.CHECK_MAX_TOKENS,
                      "schema": False, "stream": False,
                      "meta": {"statement": statement, "contradicts": contra, "passage": passage}})
    return items


REPAIR_BROKEN = [
    '```json\n{"suggestions": ["Ask what she needs right now.", "Name the frustration you hear."], "importance": 70',
    'Here is the JSON you asked for:\n{"suggestions": ["Slow down and ask one question."], "importance": 55}\nLet me know if you need more.',
    '{"suggestions": ["Acknowledge the deadline pressure", "Offer one concrete next step",], "importance": 60}',
    "{'nudge': 'ease up', 'importance': 80}",
    '{"nudge": "let them finish", "importance": "high"}',
    '{"suggestions": ["Say \\"I hear you\\" and pause.", "Ask "what would help?""], "importance": 65}',
    '{"nudge": "soften your tone" "importance": 75}',
    'suggestions: ["Thank him for flagging it.", "Ask what a good outcome looks like."]\nimportance: 40',
    '{"suggestions": ["Validate first, then ask about timing."], "importance": 50, }',
    '```\n{"nudge": "", "importance": 0}\n```\nThe delivery was fine so no nudge is needed.',
]


def build_repair() -> list[dict]:
    import audio_pipeline

    items = []
    for n, raw in enumerate(REPAIR_BROKEN):
        nudge = "nudge" in raw.split(":")[0]
        keys = ('"nudge" (string), "importance" (integer)' if nudge
                else '"suggestions" (list of strings), "importance" (integer)')
        items.append({"path": "live_repair", "id": f"r{n:02d}",
                      "system": audio_pipeline._REPAIR_SYSTEM.format(keys=keys), "user": raw,
                      "temperature": 0.0, "max_tokens": audio_pipeline.REPAIR_MAX_TOKENS,
                      "schema": False, "stream": False, "meta": {"kind": "nudge" if nudge else "suggestions"}})
    return items


def cmd_inputs(a) -> None:
    os.environ.setdefault("MINDSHIFT_DB_PATH", tempfile.NamedTemporaryFile(suffix=".db", delete=False).name)
    os.environ.setdefault("MINDSHIFT_TRIGGER_GATE", "0")
    main_tmp = Path(a.main_tmp)
    rng = random.Random(20261215)
    items: list[dict] = []
    for name, fn in (("live", lambda: build_live(main_tmp, rng)),
                     ("verifier", lambda: build_verifier(main_tmp, rng)),
                     ("batch", lambda: build_batch(main_tmp)),
                     ("score", lambda: build_score(main_tmp)),
                     ("tone_text", lambda: build_tone_text(main_tmp)),
                     ("room", lambda: build_room(main_tmp)),
                     ("repair", build_repair)):
        got = fn()
        print(f"{name}: {len(got)} requests", flush=True)
        items.extend(got)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "inputs.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    counts: dict[str, int] = {}
    for it in items:
        counts[it["path"]] = counts.get(it["path"], 0) + 1
    print(json.dumps(counts, indent=1))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def load_inputs(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "inputs.jsonl").read_text().splitlines() if l.strip()]


def load_results(out: Path, config: str) -> dict[tuple[str, str], dict]:
    p = out / "runs" / f"{config}.jsonl"
    res = {}
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                res[(r["path"], r["id"])] = r
    return res


_local = threading.local()


def _client(model: str):
    from llm_client import LLMClient

    if getattr(_local, "llm", None) is None:
        _local.llm = LLMClient(model=model)
    return _local.llm


def run_one(item: dict, model: str, thinking_paths: frozenset | set = frozenset()) -> dict:
    llm = _client(model)
    # Per-call thinking for the listed paths only (LLMClient.complete(thinking=...)).
    extra = {"thinking": "adaptive"} if item["path"] in thinking_paths else {}
    llm.last_usage = None
    llm.last_stop_reason = None
    rec = {"path": item["path"], "id": item["id"], "model": model}
    t0 = time.monotonic()
    ttft = None
    try:
        if item.get("stream"):
            stream = llm.stream_complete(system=item["system"], user=item["user"],
                                         temperature=item["temperature"], max_tokens=item["max_tokens"], **extra)
            parts = []
            for delta in stream:
                if ttft is None:
                    ttft = (time.monotonic() - t0) * 1000
                parts.append(delta)
            text = "".join(parts)
            rec["hedged"] = bool(getattr(stream, "hedged", False))
        else:
            text = llm.complete(system=item["system"], user=item["user"],
                                temperature=item["temperature"], max_tokens=item["max_tokens"], **extra)
        rec["text"] = text
    except Exception as exc:  # noqa: BLE001 — recorded, never hidden
        rec["text"] = ""
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    rec["total_ms"] = round((time.monotonic() - t0) * 1000, 1)
    rec["ttft_ms"] = round(ttft, 1) if ttft is not None else None
    rec["stop_reason"] = llm.last_stop_reason
    rec["usage"] = llm.last_usage or {}
    return rec


def cmd_run(a) -> None:
    out = Path(a.out)
    # The request knobs are read by llm_client per call, from the environment.
    for key, val in (("MINDSHIFT_LLM_THINKING", a.thinking), ("MINDSHIFT_LLM_EFFORT", a.effort),
                     ("MINDSHIFT_LLM_THINKING_HEADROOM", a.headroom)):
        if val:
            os.environ[key] = str(val)
        else:
            os.environ.pop(key, None)
    # --inputs: the same (path, id) set with a different prompt (a flagged
    # variant), recorded as its own config next to the unflagged ones.
    items = ([json.loads(l) for l in Path(a.inputs).read_text().splitlines() if l.strip()]
             if a.inputs else load_inputs(out))
    think_paths = frozenset(p for p in a.thinking_paths.split(",") if p)
    if a.paths:
        keep = set(a.paths.split(","))
        items = [i for i in items if i["path"] in keep]
    done = load_results(out, a.config)
    todo = [i for i in items if (i["path"], i["id"]) not in done]
    (out / "runs").mkdir(exist_ok=True)
    meta = {"config": a.config, "model": a.model, "thinking": a.thinking or "client default",
            "effort": a.effort or "unset", "headroom": a.headroom or 0,
            "thinking_paths": sorted(think_paths), "inputs": a.inputs or "inputs.jsonl"}
    (out / "runs" / f"{a.config}.meta.json").write_text(json.dumps(meta))
    lock = threading.Lock()
    fh = (out / "runs" / f"{a.config}.jsonl").open("a")

    def work(item):
        rec = run_one(item, a.model, think_paths)
        with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

    live = [i for i in todo if i["path"] in LIVE_PATHS]
    batch = [i for i in todo if i["path"] not in LIVE_PATHS]
    print(f"{a.config}: {len(live)} live (sequential) + {len(batch)} batch requests", flush=True)
    for i in live:
        work(i)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(work, batch))
    fh.close()
    print(f"{a.config}: done", flush=True)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def _json_obj(text: str):
    from main import parse_llm_json

    data = parse_llm_json(text)
    if not isinstance(data, dict):
        raise TypeError("not an object")
    return data


def validate(item: dict, text: str) -> tuple[bool, dict]:
    """(usable by the code path as-is, parsed fields for judging)."""
    path, meta = item["path"], item["meta"]
    try:
        if path == "live_suggestion":
            d = _json_obj(text)
            s = d.get("suggestions")
            ok = isinstance(s, list) and all(isinstance(x, str) for x in s)
            imp = d.get("importance")
            return ok, {"suggestions": s, "importance": imp,
                        "importance_ok": isinstance(imp, (int, float)) and not isinstance(imp, bool)}
        if path == "live_nudge":
            d = _json_obj(text)
            n = d.get("nudge", "")
            imp = d.get("importance")
            return isinstance(n, str), {"nudge": n.strip() if isinstance(n, str) else n, "importance": imp}
        if path == "live_repair":
            d = _json_obj(text)
            key = "nudge" if meta["kind"] == "nudge" else "suggestions"
            return key in d, d
        if path.startswith("speak_verifier"):
            import speak_verifier as sv

            speak, reason = sv.parse(text, meta["variant"])
            # parse() fails closed; the terse variants are CUT OFF by design
            # (verdict first, max_tokens 20), so "usable" = a verdict was read.
            found = reason != "unparseable"
            return found, {"speak": speak, "reason": reason, "raw": text[:80]}
        if path == "respond":
            import main

            d = _json_obj(text)
            s, tone = d.get("suggestions"), d.get("tone_score")
            ok = (isinstance(s, list) and bool(s) and all(isinstance(x, str) for x in s)
                  and isinstance(tone, dict)
                  and all(main._coerce_score(tone.get(k)) is not None for k in main.TONE_DIMENSIONS))
            return ok, {"suggestions": s, "tone_score": tone}
        if path == "score":
            import main

            d = _json_obj(text)
            ok = all(main._coerce_score(d.get(k)) is not None for k in main.TONE_DIMENSIONS)
            return ok, {k: d.get(k) for k in main.TONE_DIMENSIONS}
        if path == "tone_text":
            m = re.search(r"\{.*\}", text, re.S)
            obj = json.loads(m.group(0)) if m else None
            tone = obj.get("tone") if isinstance(obj, dict) else None
            return isinstance(tone, dict), {"tone": tone, "suggestion": (obj or {}).get("suggestion")}
        if path == "analyze":
            import main

            d = _json_obj(text)
            per = d.get("per_turn")
            aligned = main._align_per_turn(per, meta["n_turns"]) if isinstance(per, list) else None
            if aligned is None:
                return False, {"error": "misaligned per_turn"}
            heats = [e.get("heat") if isinstance(e, dict) else None for e in aligned[0]]
            rest = {k: v for k, v in d.items() if k != "per_turn"}
            return True, {"heats": heats, "padded": aligned[1], "rest": rest,
                          "per_turn": aligned[0]}
        if path == "counterfactual":
            d = _json_obj(text)
            sim = d.get("simulated_heat")
            ok = (isinstance(d.get("rewritten_text"), str) and d["rewritten_text"].strip() != ""
                  and isinstance(d.get("rationale"), str) and d["rationale"].strip() != ""
                  and isinstance(sim, list) and len(sim) == meta["expected"]
                  and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in sim))
            return ok, {"rewritten_text": d.get("rewritten_text"), "rationale": d.get("rationale"),
                        "simulated_heat": sim}
        if path == "reflect":
            import live_sessions

            d = _json_obj(text)
            refl = live_sessions.parse_reflections(d, meta["self_indexes"])
            return len(refl) == len(meta["self_indexes"]), {"reflections": refl,
                                                           "asked": len(meta["self_indexes"])}
        if path == "room_answer":
            import room_mode

            return True, room_mode.parse_answer(text)
        if path == "room_check":
            import room_heads_up

            s = re.sub(r"```(?:json)?", "", text).strip()
            a_, b_ = s.find("{"), s.rfind("}")
            obj = json.loads(s[a_: b_ + 1])
            flagged = room_heads_up.parse_check(text) is not None
            return isinstance(obj.get("contradicts"), bool), {
                "flagged": flagged, "contradicts": obj.get("contradicts"),
                "confidence": obj.get("confidence"), "reason": obj.get("reason")}
        if path in ("insights", "watch_summary"):
            return bool(text.strip()), {"text": text.strip()}
    except Exception as exc:  # noqa: BLE001 — that IS the parse failure
        return False, {"error": f"{type(exc).__name__}: {str(exc)[:120]}", "raw": text[:200]}
    raise ValueError(path)


def pct(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(p / 100 * len(values)) - 1))]


def auc(y, s):
    pos = [v for v, t in zip(s, y) if t]
    neg = [v for v, t in zip(s, y) if not t]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


def ground_truth(path: str, rows: list[tuple[dict, dict, bool, dict]]) -> dict:
    """rows: (item, result, ok, parsed)."""
    out: dict = {}
    if path.startswith("speak_verifier"):
        lab = [(it["meta"]["should_stay_silent"], p.get("speak") is True) for it, r, ok, p in rows
               if it["meta"]["should_stay_silent"] is not None]
        if lab:
            agree = sum(speak == (not silent) for silent, speak in lab)
            sil = [speak for silent, speak in lab if silent]
            spk = [speak for silent, speak in lab if not silent]
            out = {"metric": "agreement with Sonnet reference labels", "n": len(lab), "k": agree,
                   "value": round(agree / len(lab), 3), "ci95": wilson(agree, len(lab)),
                   "false_speak": round(sum(sil) / len(sil), 3) if sil else None, "n_should_silent": len(sil),
                   "speak_recall": round(sum(spk) / len(spk), 3) if spk else None, "n_should_speak": len(spk)}
        out["speak_rate_all"] = round(sum(p.get("speak") is True for *_, p in rows) / len(rows), 3)
    elif path == "tone_text":
        import tone_eval

        y = [it["meta"]["hot"] for it, *_ in rows]
        tones = [p.get("tone") if ok else None for it, r, ok, p in rows]
        s = [tone_eval.text_score(t) for t in tones]
        pred = [tone_eval.text_is_escalated(t) for t in tones]
        tp = sum(a and b for a, b in zip(y, pred)); tn = sum((not a) and (not b) for a, b in zip(y, pred))  # noqa: E702
        npos, nneg = sum(y), len(y) - sum(y)
        out = {"metric": "escalation AUC (truth = scripted angry)", "n": len(y), "value": round(auc(y, s), 3),
               "rule_balanced_accuracy": round((tp / npos + tn / nneg) / 2, 3),
               "rule_recall": round(tp / npos, 3), "rule_specificity": round(tn / nneg, 3)}
    elif path == "score":
        checks = hits = 0
        for it, r, ok, p in rows:
            exp = it["meta"].get("expected")
            if not exp:
                continue
            for dim, (lo, hi) in exp.items():
                if dim in p:
                    checks += 1
                    hits += isinstance(p[dim], (int, float)) and lo <= p[dim] <= hi
        out = {"metric": "scores inside the hand-set expected range (8 texts x 4 dims)", "n": checks,
               "k": hits, "value": round(hits / checks, 3) if checks else None, "ci95": wilson(hits, checks)}
    elif path == "room_answer":
        hits = sum((p.get("known") is True) == it["meta"]["known"] for it, r, ok, p in rows if ok)
        out = {"metric": "known/unknown flag correct", "n": len(rows), "k": hits,
               "value": round(hits / len(rows), 3), "ci95": wilson(hits, len(rows))}
    elif path == "room_check":
        hits = sum(bool(p.get("flagged")) == it["meta"]["contradicts"] for it, r, ok, p in rows)
        fp = sum(bool(p.get("flagged")) and not it["meta"]["contradicts"] for it, r, ok, p in rows)
        out = {"metric": "contradiction flag correct", "n": len(rows), "k": hits,
               "value": round(hits / len(rows), 3), "ci95": wilson(hits, len(rows)), "false_flags": fp}
    elif path == "live_nudge":
        lab = [(it["meta"]["expect_nudge"], bool(p.get("nudge")) and (p.get("importance") or 0) >= 30)
               for it, r, ok, p in rows if it["meta"].get("expect_nudge") is not None and ok]
        if lab:
            hits = sum(e == g for e, g in lab)
            out = {"metric": "scene self turns: nudge vs hand-authored expectation", "n": len(lab), "k": hits,
                   "value": round(hits / len(lab), 3), "ci95": wilson(hits, len(lab)),
                   "expected_nudges": sum(e for e, _ in lab), "hit": sum(e and g for e, g in lab),
                   "false_nudges": sum((not e) and g for e, g in lab)}
        out["nonempty_nudge_rate"] = round(sum(bool(p.get("nudge")) for *_, p in rows) / len(rows), 3)
    return out


def score_config(out: Path, config: str, inputs: list[dict]) -> dict:
    res = load_results(out, config)
    meta = json.loads((out / "runs" / f"{config}.meta.json").read_text())
    pin, pout = price_for(meta["model"])
    by_path: dict[str, list] = {}
    for it in inputs:
        r = res.get((it["path"], it["id"]))
        if r is None:
            continue
        ok, parsed = validate(it, r.get("text") or "")
        by_path.setdefault(it["path"], []).append((it, r, ok, parsed))
    summary = {"meta": meta, "paths": {}}
    total_cost = 0.0
    for path, rows in by_path.items():
        n = len(rows)
        usage_in = sum(r["usage"].get("input_tokens", 0) for _, r, _, _ in rows)
        usage_out = sum(r["usage"].get("output_tokens", 0) for _, r, _, _ in rows)
        cost = usage_in * pin / 1e6 + usage_out * pout / 1e6
        total_cost += cost
        totals = [r["total_ms"] for _, r, _, _ in rows if not r.get("error")]
        ttfts = [r["ttft_ms"] for _, r, _, _ in rows if r.get("ttft_ms") is not None]
        chars = [len(r.get("text") or "") for _, r, _, _ in rows]
        summary["paths"][path] = {
            "n": n,
            "errors": sum(bool(r.get("error")) for _, r, _, _ in rows),
            "error_samples": sorted({r["error"][:90] for _, r, _, _ in rows if r.get("error")})[:3],
            "refusals": sum(r.get("stop_reason") == "refusal" or "refus" in (r.get("error") or "")
                            for _, r, _, _ in rows),
            "truncated": sum(r.get("stop_reason") == "max_tokens" for _, r, _, _ in rows),
            "unusable": sum(not ok for _, _, ok, _ in rows),
            "empty": sum(not (r.get("text") or "").strip() for _, r, _, _ in rows),
            "fenced": sum((r.get("text") or "").lstrip().startswith("```") for _, r, _, _ in rows),
            "hedged": sum(bool(r.get("hedged")) for _, r, _, _ in rows),
            "max_tokens_sent": max(it["max_tokens"] for it, *_ in rows),
            "out_chars_mean": round(statistics.mean(chars), 1),
            "out_tokens_mean": round(usage_out / n, 1), "out_tokens_max": max(
                r["usage"].get("output_tokens", 0) for _, r, _, _ in rows),
            "in_tokens_mean": round(usage_in / n, 1),
            "total_ms_p50": pct(totals, 50), "total_ms_p95": pct(totals, 95),
            "ttft_ms_p50": pct(ttfts, 50), "ttft_ms_p95": pct(ttfts, 95),
            "cost_usd": round(cost, 5), "cost_per_1k_calls_usd": round(cost / n * 1000, 4),
            "truth": ground_truth(path, rows),
        }
    summary["cost_usd"] = round(total_cost, 4)
    return summary


def cmd_score(a) -> None:
    os.environ.setdefault("MINDSHIFT_DB_PATH", tempfile.NamedTemporaryFile(suffix=".db", delete=False).name)
    out = Path(a.out)
    inputs = load_inputs(out)
    configs = sorted(p.name.removesuffix(".meta.json") for p in (out / "runs").glob("*.meta.json"))
    allsum = {c: score_config(out, c, inputs) for c in configs}
    (out / "scores.json").write_text(json.dumps(allsum, indent=1))
    cols = ("n", "errors", "truncated", "unusable", "fenced", "out_tokens_mean", "total_ms_p50",
            "total_ms_p95", "ttft_ms_p50", "cost_per_1k_calls_usd")
    for path in sorted({p for s in allsum.values() for p in s["paths"]}):
        print(f"\n== {path}")
        print(f"{'config':24s} " + " ".join(f"{c[:12]:>12s}" for c in cols) + "  truth")
        for c in configs:
            row = allsum[c]["paths"].get(path)
            if not row:
                continue
            t = row["truth"]
            truth = f"{t.get('value')} (n={t.get('n')})" if t.get("value") is not None else ""
            print(f"{c:24s} " + " ".join(f"{str(row[k]):>12s}" for k in cols) + f"  {truth}")
    print("\ncost per config:", {c: s["cost_usd"] for c, s in allsum.items()})


# ---------------------------------------------------------------------------
# blind pairs
# ---------------------------------------------------------------------------

BLIND_PATHS = ("live_suggestion", "live_nudge", "respond", "analyze", "counterfactual", "reflect",
               "insights", "watch_summary", "room_answer")


def _show(item: dict) -> dict:
    m = item["meta"]
    keep = {k: m[k] for k in ("turn", "context", "setting", "slider", "question", "pivot", "emotion",
                              "self_indexes") if k in m and m[k] is not None}
    if "turns" in m:
        keep["transcript"] = [f"{i}. [{t['speaker']}] {t['text']}" for i, t in enumerate(m["turns"])]
    return keep


def _present(path: str, ok: bool, parsed: dict) -> dict:
    """What the judge sees: parsed fields only (never raw text, fences, or
    anything else that could identify the model)."""
    if not ok:
        return {"UNUSABLE": True}
    if path == "analyze":
        rest = parsed["rest"]
        return {"heats": parsed["heats"], "padded_turns": parsed["padded"],
                "markers": [(e.get("markers"), e.get("trigger_phrase")) for e in parsed["per_turn"]],
                **{k: v for k, v in rest.items() if not k.startswith("_")}}
    if path == "live_suggestion":
        return {"suggestions": parsed["suggestions"], "importance": parsed["importance"]}
    return parsed


def cmd_blind(a) -> None:
    os.environ.setdefault("MINDSHIFT_DB_PATH", tempfile.NamedTemporaryFile(suffix=".db", delete=False).name)
    out = Path(a.out)
    inputs = load_inputs(out)
    ra, rb = load_results(out, a.a), load_results(out, a.b)
    paths = a.paths.split(",") if a.paths else BLIND_PATHS
    # Unpredictable from the script text: the judge cannot recompute the order.
    rng = random.Random(int.from_bytes(os.urandom(8), "big"))
    pairs, key = [], {}
    for it in inputs:
        k = (it["path"], it["id"])
        if it["path"] not in paths or k not in ra or k not in rb:
            continue
        pa = _present(it["path"], *validate(it, ra[k].get("text") or ""))
        pb = _present(it["path"], *validate(it, rb[k].get("text") or ""))
        pid = hashlib.sha1(f"{a.tag}|{k}|{rng.random()}".encode()).hexdigest()[:10]
        if json.dumps(pa, sort_keys=True) == json.dumps(pb, sort_keys=True) or (
                it["path"] == "live_nudge" and pa.get("nudge") == "" and pb.get("nudge") == ""):
            # Nothing to judge: the product would do the same thing.
            key[pid] = {"path": it["path"], "id": it["id"], "X": a.a, "Y": a.b, "auto": "tie"}
            continue
        flip = rng.random() < 0.5
        pairs.append({"pair": pid, "path": it["path"], "input": _show(it),
                      "X": pb if flip else pa, "Y": pa if flip else pb})
        key[pid] = {"path": it["path"], "id": it["id"], "X": a.b if flip else a.a, "Y": a.a if flip else a.b}
    rng.shuffle(pairs)
    d = out / "blind" / a.tag
    d.mkdir(parents=True, exist_ok=True)
    for path in paths:
        sub = [p for p in pairs if p["path"] == path]
        if sub:
            (d / f"pairs-{path}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in sub))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(pairs)} pairs -> {d} (do not open key.json before judging)")


def sign_test(wins: int, losses: int) -> dict:
    """Two-sided exact sign test on the non-tied pairs + a 95% Clopper-Pearson
    interval for the candidate's share of them."""
    n = wins + losses
    if n == 0:
        return {"n_decided": 0, "p": 1.0, "share": None, "ci95": (None, None)}
    tail = sum(math.comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n
    p = min(1.0, 2 * tail)

    def cdf(k: int, q: float) -> float:
        return sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(0, k + 1))

    def solve(f, target: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    # lower bound: P(X >= wins | q) = 0.025 (increasing in q)
    low = 0.0 if wins == 0 else 1.0 - solve(lambda r: 1 - cdf(wins - 1, 1 - r), 0.025)
    high = 1.0 if wins == n else solve(lambda q: cdf(wins, q), 0.025)
    return {"n_decided": n, "p": round(p, 4), "share": round(wins / n, 3),
            "ci95": (round(low, 3), round(high, 3))}


def cmd_tally(a) -> None:
    out = Path(a.out)
    d = out / "blind" / a.tag
    key = json.loads((d / "key.json").read_text())
    verdicts = {}
    for f in sorted(d.glob("judged-*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                verdicts[r["pair"]] = r
    res: dict[str, dict] = {}
    missing = 0
    for pid, k in key.items():
        row = res.setdefault(k["path"], {"win": 0, "tie": 0, "loss": 0, "auto_tie": 0, "notes": []})
        if k.get("auto") == "tie":
            row["tie"] += 1
            row["auto_tie"] += 1
            continue
        v = verdicts.get(pid)
        if v is None:
            missing += 1
            continue
        if v["verdict"] == "tie":
            row["tie"] += 1
        else:
            won = k[v["verdict"]]
            row["win" if won == a.candidate else "loss"] += 1
            row["notes"].append({"id": k["id"], "better": won, "why": v.get("why", "")})
    total = {"win": 0, "tie": 0, "loss": 0}
    for path, row in res.items():
        row["sign_test"] = sign_test(row["win"], row["loss"])
        for kk in total:
            total[kk] += row[kk]
    summary = {"tag": a.tag, "candidate": a.candidate, "unjudged": missing, "paths": res,
               "all": {**total, "sign_test": sign_test(total["win"], total["loss"])}}
    (d / "tally.json").write_text(json.dumps(summary, indent=1))
    for path, row in res.items():
        print(f"{path:16s} W{row['win']:3d} T{row['tie']:3d} L{row['loss']:3d}  {row['sign_test']}")
    print("ALL", summary["all"], "unjudged", missing)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("--out", required=True)
    p.add_argument("--main-tmp", default=str(ROOT / "tmp"),
                   help="tmp/ of the main checkout (judge batches live there)")
    p.set_defaults(fn=cmd_inputs)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--thinking", default="", choices=("", "adaptive", "disabled"))
    p.add_argument("--effort", default="", choices=("", "low", "medium", "high"))
    p.add_argument("--headroom", type=int, default=0)
    p.add_argument("--paths", default="")
    p.add_argument("--thinking-paths", default="",
                   help="comma list of paths that get per-call adaptive thinking")
    p.add_argument("--inputs", default="", help="alternate inputs file (same path/ids)")
    p.add_argument("--jobs", type=int, default=3)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("score")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("blind")
    p.add_argument("--out", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--paths", default="")
    p.set_defaults(fn=cmd_blind)
    p = sub.add_parser("tally")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--candidate", required=True, help="config name counted as the winner side")
    p.set_defaults(fn=cmd_tally)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

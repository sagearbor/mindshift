"""Emotion labels from the transcript (words only), one small LLM call per window of turns.

Why this exists: on natural dialogue the voice emotion models score below
"always neutral", while an LLM reading the transcript does much better
(eval/emotion_fusion, 2026-12-15). Nothing on the server named emotions from
text before this module; the nearest thing, the live "text tone" label, maps
to the six emotions poorly (43% on MELD test).

Measured 2026-12-15 on MELD test (n=1,615 lines, TV dialogue, claude-haiku-5-5,
eval/emotion_text): this prompt + neutral rule 69.5% accuracy / 0.539 macro-F1,
vs 67.8% / 0.480 for a short one-line prompt (accuracy gain not significant,
macro-F1 gain is) and 53.8% for always-neutral. Numbers and caveats (it is a
sitcom; neutral is rarer there than in real talk): eval/emotion_text/README.md.

DARK: nothing calls the LLM unless ``MINDSHIFT_TEXT_EMOTION`` is on.
The prompt text below is the text that was scored; changing a byte of it
means re-running the eval.

Pure apart from the ``complete`` callable handed to :func:`label_turns`.
"""
from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

logger = logging.getLogger(__name__)

LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]
NEUTRAL = "neutral"

WINDOW = 12          # turns labelled per call
CONTEXT = 6          # earlier turns shown as context to a later window
SINGLE_CALL_MAX = 16  # a conversation this short is labelled in one call
# Predict the strongest non-neutral label when its probability is at least this
# fraction of neutral's. Chosen on MELD dev from a fixed grid (1.0 = plain argmax).
# MELD is 49% neutral; real conversations are calmer, so raise this (toward 1.0)
# if it over-calls emotion on real sessions.
NEUTRAL_RATIO = 0.6
TOKENS_PER_TURN = 60
MAX_PARALLEL = 4

WINDOW_BASE = (
    "You label the emotion each speaker is expressing in the turns of a spoken conversation, "
    "using only the words (you cannot hear the voice). Labels: anger, disgust, fear, happiness, "
    "neutral, sadness. Most everyday turns are neutral; only move weight off neutral when the "
    "words or the conversation so far give a reason. "
    "You get numbered turns. Label ONLY the turns listed under 'Turns to label'; earlier turns "
    "are context. Reply with ONLY a JSON array, one object per turn to label, in order: "
    '[{"i":<turn number>,"anger":5,"disgust":0,"fear":0,"happiness":10,"neutral":80,"sadness":5}, ...] '
    "- integer percentages summing to 100 for every label. No other text."
)

RUBRIC = (
    "\n\nHow to decide:\n"
    "- Judge the feeling the SPEAKER is showing in that turn, in context - not the topic, and not "
    "how the listener feels. Use the turns before it: a short reply ('Fine.', 'Okay.', 'What?') "
    "takes its feeling from what it answers.\n"
    "- neutral: statements of fact, questions, plans, greetings, instructions, polite filler, "
    "mild curiosity or puzzlement, plain agreement or disagreement, and surprise without a clear "
    "good or bad feeling. This is the largest group.\n"
    "- happiness: joy, excitement, affection, gratitude, pride, relief, amusement, playful teasing "
    "or joking, enthusiastic agreement ('That's great!', 'I love it'). A merely polite 'thanks' or "
    "'okay, good' is neutral.\n"
    "- anger: irritation, frustration, exasperation, accusing, snapping, hostile sarcasm, indignant "
    "protest ('Are you kidding me?'), sharp commands. Calm disagreement is neutral.\n"
    "- sadness: hurt, disappointment, grief, loneliness, regret, feeling rejected, a heartfelt or "
    "defeated apology, giving up. A routine 'sorry' is neutral.\n"
    "- fear: worry, dread, nervousness, panic, feeling threatened or caught out, anxious pleading.\n"
    "- disgust: revulsion or strong distaste at something gross or morally repellent ('Ew', "
    "'That's sick'), contempt for a thing or act.\n"
    "- Strong punctuation, repeated words, exclamations, swearing or interjections ('Oh my God', "
    "'Ugh', 'Yay', 'Come on!') are evidence of emotion; decide which one from the context.\n"
    "- When a turn shows a clear feeling, commit to it (60 or more on that label). When the words "
    "would sound the same from a calm person, keep most weight on neutral. Do not hedge every "
    "turn at 50/50."
)

FEWSHOT = (
    "\n\nExample (invented):\n"
    "1. Dana: Did you move my keys again?\n"
    "2. Lee: They're on the hook by the door.\n"
    "3. Dana: I have asked you a hundred times to leave my stuff alone!\n"
    "4. Lee: Okay. I'm sorry, I really am. I keep letting you down.\n"
    "5. Dana: Wait, is that the letter from the clinic? What does it say?\n"
    "6. Lee: I got the job! They want me to start Monday!\n"
    "7. Dana: Ugh, and there's something furry growing in this mug.\n"
    "8. Lee: I'll wash it after lunch.\n"
    "Reply:\n"
    '[{"i":1,"anger":30,"disgust":0,"fear":0,"happiness":0,"neutral":70,"sadness":0},'
    '{"i":2,"anger":0,"disgust":0,"fear":0,"happiness":0,"neutral":100,"sadness":0},'
    '{"i":3,"anger":90,"disgust":0,"fear":0,"happiness":0,"neutral":10,"sadness":0},'
    '{"i":4,"anger":0,"disgust":0,"fear":0,"happiness":0,"neutral":15,"sadness":85},'
    '{"i":5,"anger":0,"disgust":0,"fear":65,"happiness":0,"neutral":35,"sadness":0},'
    '{"i":6,"anger":0,"disgust":0,"fear":0,"happiness":95,"neutral":5,"sadness":0},'
    '{"i":7,"anger":5,"disgust":85,"fear":0,"happiness":0,"neutral":10,"sadness":0},'
    '{"i":8,"anger":0,"disgust":0,"fear":0,"happiness":0,"neutral":100,"sadness":0}]'
)

SYSTEM_PROMPT = WINDOW_BASE + RUBRIC + FEWSHOT


def enabled() -> bool:
    """Default OFF. ``MINDSHIFT_TEXT_EMOTION=1`` (or true/on/yes) turns it on."""
    return (os.getenv("MINDSHIFT_TEXT_EMOTION") or "").strip().lower() in ("1", "true", "on", "yes")


def plan_windows(n: int) -> list[tuple[int, int, int]]:
    """Split ``n`` turns into calls -> ``[(context_start, start, end)]`` (0-based, end exclusive)."""
    if n <= 0:
        return []
    if n <= SINGLE_CALL_MAX:
        return [(0, 0, n)]
    return [(max(0, s - CONTEXT), s, min(n, s + WINDOW)) for s in range(0, n, WINDOW)]


def window_user(context, turns) -> str:
    """context / turns: lists of (number, speaker, text). Turns to label come last."""
    lines = []
    if context:
        lines.append("Earlier turns (context only):")
        lines += [f"{n}. {s}: {t}" for n, s, t in context]
        lines.append("")
    lines.append("Turns to label:")
    lines += [f"{n}. {s}: {t}" for n, s, t in turns]
    return "\n".join(lines)


def parse_probs(d) -> list[float] | None:
    try:
        v = [max(0.0, float(d.get(k, 0))) for k in LABELS]
    except (ValueError, TypeError, AttributeError):
        return None
    s = sum(v)
    return [x / s for x in v] if s > 0 else None


def parse_window(raw: str | None) -> dict[int, list[float]]:
    """-> {turn number: [6 probs]}; turns the model skipped or garbled are simply absent."""
    m = re.search(r"\[.*\]", raw or "", re.S)
    out: dict[int, list[float]] = {}
    if not m:
        return out
    try:
        arr = json.loads(m.group(0))
    except ValueError:
        arr = []
        for om in re.finditer(r"\{[^{}]*\}", m.group(0)):
            try:
                arr.append(json.loads(om.group(0)))
            except ValueError:
                pass
    for obj in arr if isinstance(arr, list) else []:
        if not isinstance(obj, dict):
            continue
        p = parse_probs(obj)
        try:
            i = int(obj.get("i"))
        except (TypeError, ValueError):
            continue
        if p is not None:
            out[i] = p
    return out


def decide(probs: Sequence[float], neutral_ratio: float = NEUTRAL_RATIO) -> tuple[str, float]:
    """(label, probability of that label). The strongest non-neutral label wins when
    its probability is >= ``neutral_ratio`` * P(neutral); otherwise neutral."""
    neu = LABELS.index(NEUTRAL)
    k = max((i for i in range(len(LABELS)) if i != neu), key=lambda i: probs[i])
    if probs[k] > 0 and probs[k] >= neutral_ratio * probs[neu]:
        return LABELS[k], float(probs[k])
    return NEUTRAL, float(probs[neu])


def label_turns(
    turns: Sequence[tuple[str, str]],
    complete: Callable[..., str],
    neutral_ratio: float = NEUTRAL_RATIO,
) -> list[dict | None]:
    """Label every ``(speaker, text)`` turn -> one ``{"label", "confidence", "probs"}``
    per turn, index-aligned. ``None`` where the model gave nothing usable or the
    call failed: an honest gap, never a made-up "neutral".

    ``complete(system=, user=, temperature=, max_tokens=)`` is ``LLMClient.complete``.
    Blocking; call it off the event loop.
    """
    out: list[dict | None] = [None] * len(turns)

    def one(window: tuple[int, int, int]) -> None:
        c, s, e = window
        user = window_user(
            [(k + 1, turns[k][0], turns[k][1]) for k in range(c, s)],
            [(k + 1, turns[k][0], turns[k][1]) for k in range(s, e)],
        )
        try:
            raw = complete(system=SYSTEM_PROMPT, user=user, temperature=0.0,
                           max_tokens=TOKENS_PER_TURN * (e - s) + 60)
        except Exception as exc:  # noqa: BLE001 - emotion labels are optional; never sink the caller
            logger.warning("text emotion call failed for turns %d-%d: %s", s, e - 1, exc)
            return
        got = parse_window(raw)
        for k in range(s, e):
            probs = got.get(k + 1)
            if probs is None:
                continue
            label, conf = decide(probs, neutral_ratio)
            out[k] = {"label": label, "confidence": round(conf, 4),
                      "probs": {lab: round(p, 4) for lab, p in zip(LABELS, probs)}}

    windows = plan_windows(len(turns))
    if len(windows) <= 1:
        for w in windows:
            one(w)
    else:
        with ThreadPoolExecutor(min(MAX_PARALLEL, len(windows))) as pool:
            list(pool.map(one, windows))
    return out

"""Quiet coach, prompt v4: one short prompt, one line or silence.

Why (overnight 2026-12-15, lane coach-prompt): production is moving from
claude-haiku-4-5 to claude-haiku-5-5, which follows instructions more
literally. The shipped prompts ask for "exactly 3 short cues" on every call
after someone else speaks and leave "is this worth saying" to a 0-100
importance number; prompt v3 (coach_prompt_v3) named the trigger but never
chose silence on DEV. v4 is a single prompt for every turn (the wearer's,
someone else's, an unidentified voice's):

* it says what the whisper is for and what it costs, so silence is a
  reasoned choice and not a rule to pattern-match;
* it says in two sentences when to whisper and when to stay silent (a long
  bulleted list of cases scored no better on DEV), then gives a short worked
  example set that includes silent answers;
* it asks for ONE line (or ""), tied to something actually said.

Measured in scripts/recreplay/coach_prompt_eval.py (rubric:
scripts/recreplay/RUBRIC_coach_prompt.md).

Behind ``MINDSHIFT_COACH_PROMPT_V4`` (default OFF). With the flag off none of
this module is reached and every prompt is byte-identical to before. When
both v3 and v4 are on, v4 wins.

Output contract (one JSON object)::

    {"line": "<=10 words, or empty>", "importance": 0-100}

``importance`` keeps its production meaning (the interject slider's speak
gate reads it), so a line can be shown without being voiced.
"""

from __future__ import annotations

import os
import re

FLAG = "MINDSHIFT_COACH_PROMPT_V4"
MAX_WORDS = 10
IDENTITIES = ("self", "other", "unknown")


def enabled() -> bool:
    """MINDSHIFT_COACH_PROMPT_V4 (default OFF; read at call time)."""
    return os.getenv(FLAG, "").strip().lower() in ("1", "true", "on", "yes")


_JOB = (
    "You are a quiet coach in the earpiece of one person in a live "
    "conversation (the wearer). You read a rough machine transcript: turns "
    "are often fragments, words are misheard, and speakers can be mixed up.\n\n"
    "A whisper pulls the wearer's attention away from the person in front of "
    "them, so most turns need none. Whisper only when this turn shows a "
    "moment the wearer would want help with AND you can name a specific next "
    "move. Otherwise stay silent."
)

_WHEN = (
    "Whisper when someone in the conversation is upset, hurt, blaming, or "
    "putting the wearer on the spot. Stay silent for everything else "
    "(ordinary talk, long explanations, calm or repairing turns, garbled "
    "turns) and whenever you could only say something generic."
)

_HOW = (
    "A whisper is ONE line of at most {max_words} words telling the wearer "
    "what to do in their next sentence, tied to something actually said. "
    "Plain and kind; no praise, no speaker labels, no facts nobody said."
)

# Invented situations: none of these turns is in any eval item. Dropping the
# examples cost most of the "good" lines on DEV (7 -> 1 of 51 moments).
_EXAMPLES = (
    "Examples (turn -> answer):\n"
    "- Other: \"You promised you'd call the school and you didn't. Again.\" -> "
    "{{\"line\": \"Own the missed call; say when you'll make it\", \"importance\": 85}}\n"
    "- You: \"Fine, whatever, do what you want, you always do.\" -> "
    "{{\"line\": \"Take back 'you always do'; say what you want\", \"importance\": 88}}\n"
    "- Other: \"So are you actually coming Saturday or not?\" -> "
    "{{\"line\": \"Answer yes or no first, then the reason\", \"importance\": 70}}\n"
    "- You: \"You're right, I'm sorry, I should have asked first.\" -> "
    "{{\"line\": \"\", \"importance\": 0}}\n"
    "- Other: \"The delivery comes Tuesday between nine and noon.\" -> "
    "{{\"line\": \"\", \"importance\": 0}}\n"
    "- Other: \"and then the the one that we\" -> "
    "{{\"line\": \"\", \"importance\": 0}}"
)

_WHO = {
    "self": (
        "This turn is the wearer's own. Coach how they came across; do not "
        "answer them."
    ),
    "other": (
        "This turn is from someone else. Coach the wearer's next move."
    ),
    "unknown": (
        "It is not yet known which speaker is the wearer, so this turn may be "
        "theirs or someone else's. Whisper only if the line would help "
        "whoever the wearer is; never attribute words to anyone."
    ),
}

# "importance" is framed as the spoken-or-shown choice it really is (the
# speak gate voices a line at >= the interject level, 80 by default). The
# earlier 0-100 "how much" scale left good lines at 60-72, shown but unheard.
_CONTRACT = (
    "Respond with ONLY a JSON object (no prose, no code fences): "
    "{{\"line\": \"...\", \"importance\": N}}. \"line\" is the whisper, or \"\" "
    "to stay silent. \"importance\" (integer 0-100) decides whether the line "
    "is spoken in the wearer's ear or only shown on their screen: give 85 or "
    "more when someone is angry, hurt or refusing right now, so the wearer "
    "should hear it at once; give 60 when it can wait on the screen; 0 when "
    "the line is empty."
)


def _stance(slider: int, identity: str) -> str:
    """The empathy dial. The direction of a self-turn correction follows the
    dial (a hard product rule: never an always-soften coach)."""
    if slider <= 20:
        return ("The wearer wants to come across firm and direct: help them "
                "hold their ground without hostility, and never tell them to "
                "soften.")
    if slider <= 50:
        return ("The wearer wants to be fair and clear: firmer when they "
                "over-hedge or over-apologize, warmer when they turn harsh.")
    if slider <= 80:
        return ("The wearer wants to come across warm: help them acknowledge "
                "the other person before making their own point.")
    return ("The wearer wants to be fully warm and validating: no "
            "redirecting, no challenging.")


def system_prompt(
    identity: str, slider: int, role: str | None = None, *,
    relationship: str | None = None, session_context: str | None = None,
    library: bool = False,
) -> str:
    """The v4 system prompt for a turn from ``identity`` (self/other/unknown)."""
    from main import LIBRARY_RULES, _coach_context_block, _wearer_context_block  # lazy

    who = _WHO[identity if identity in _WHO else "unknown"]
    parts = [_JOB, _WHEN, _HOW.format(max_words=MAX_WORDS), _stance(slider, identity)]
    block = _coach_context_block(role, relationship)
    if block:
        parts.append(block)
    background = _wearer_context_block(session_context)
    if background:
        parts.append(background)
    if library:
        parts.append(LIBRARY_RULES)
    parts += [_EXAMPLES.format(), who, _CONTRACT.format()]
    return "\n\n".join(p for p in parts if p)


_TRIGGER_LABEL = {
    "heat": "heated words on this turn",
    "floor": "the wearer has held the floor a long time",
    "question": "a direct question to the wearer",
    "library": "a phrase from the wearer's library",
}


def trigger_note(triggers: tuple[str, ...] | list[str], evidence: dict[str, str] | None = None) -> str:
    """One user-turn sentence saying which cheap detector flagged the turn
    ("" when none did). It is a hint: detectors misfire, so the prompt still
    lets the model stay silent."""
    evidence = evidence or {}
    parts = []
    for t in ("heat", "floor", "question", "library"):
        if t in (triggers or ()):
            ev = (evidence.get(t) or "").strip()
            parts.append(_TRIGGER_LABEL[t] + (f" ({ev})" if ev else ""))
    if not parts:
        return ""
    return ("An automatic detector flagged this turn: " + "; ".join(parts) +
            ". Detectors misfire; judge the turn yourself.")


# ---------------------------------------------------------------------------
# Parse + post-filter
# ---------------------------------------------------------------------------


def parse(data: object) -> tuple[str, int]:
    """(line, importance) from the model's parsed JSON. Anything off contract
    is silence. A line with a missing/invalid importance fails OPEN to 100,
    as the production prompts do."""
    if not isinstance(data, dict):
        return "", 0
    line = data.get("line")
    if not isinstance(line, str) or not line.strip():
        return "", 0
    raw = data.get("importance")
    imp = 100 if isinstance(raw, bool) or not isinstance(raw, (int, float)) else max(0, min(100, int(raw)))
    return line.strip(), imp


_PRAISE = re.compile(
    r"\b(great|good|nice|well)\s+(job|work|point|one|going|call|move)\b|\bnicely\b|\bwell done\b|"
    r"\bproud\b|\bkeep it up\b|\bhold that tone\b", re.I)


def post_filter(line: str, context: str) -> tuple[str, str | None]:
    """(line, None) when the line may stand, ("", reason) when it is dropped:
    a raw speaker label, too long to whisper, praise, or a name nobody said."""
    from coach_gate import has_label
    from coach_prompt_v3 import _foreign_names, _words

    if not line or not line.strip():
        return "", "empty"
    if has_label(line) or re.search(r"\bthe wearer\b", line, re.I):
        return "", "label"
    if len(_words(line)) > MAX_WORDS + 2:
        return "", "too_long"
    if _PRAISE.search(line):
        return "", "praise"
    if _foreign_names(line, context):
        return "", "unseen_name"
    return line, None

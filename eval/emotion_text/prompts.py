"""Prompt variants for the transcript-emotion study (2026-12-15, lane emotion-text).

Every few-shot line below was invented for this file; none comes from MELD or any corpus.
"""
import json
import re

LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]

# (b) window labelling: the texts below live in server/text_emotion.py (the shipped copy).
from server.text_emotion import FEWSHOT, RUBRIC, WINDOW_BASE, parse_probs, parse_window, window_user  # noqa: E402,F401

FEWSHOT2 = (
    "\n\nSecond example (invented):\n"
    "1. Priya: Guess who finally fixed the sink.\n"
    "2. Tom: No way. You? The woman who once glued her own sleeve to a shelf?\n"
    "3. Priya: Ha! Okay, that was one time.\n"
    "4. Tom: So, are your parents still coming on Friday?\n"
    "5. Priya: Yeah.\n"
    "6. Tom: You don't sound thrilled.\n"
    "7. Priya: Dad's going to ask about the wedding again and I just... I can't do that conversation right now.\n"
    "8. Tom: Oh. Right.\n"
    "9. Priya: What if he finds out we cancelled the venue?\n"
    "10. Tom: Seriously? You still haven't told him? Unbelievable.\n"
    "Reply:\n"
    '[{"i":1,"anger":0,"disgust":0,"fear":0,"happiness":75,"neutral":25,"sadness":0},'
    '{"i":2,"anger":0,"disgust":0,"fear":0,"happiness":70,"neutral":30,"sadness":0},'
    '{"i":3,"anger":5,"disgust":0,"fear":0,"happiness":75,"neutral":20,"sadness":0},'
    '{"i":4,"anger":0,"disgust":0,"fear":0,"happiness":0,"neutral":100,"sadness":0},'
    '{"i":5,"anger":0,"disgust":0,"fear":5,"happiness":0,"neutral":65,"sadness":30},'
    '{"i":6,"anger":0,"disgust":0,"fear":0,"happiness":0,"neutral":90,"sadness":10},'
    '{"i":7,"anger":10,"disgust":0,"fear":15,"happiness":0,"neutral":10,"sadness":65},'
    '{"i":8,"anger":0,"disgust":0,"fear":0,"happiness":0,"neutral":80,"sadness":20},'
    '{"i":9,"anger":0,"disgust":0,"fear":85,"happiness":0,"neutral":15,"sadness":0},'
    '{"i":10,"anger":85,"disgust":5,"fear":0,"happiness":0,"neutral":10,"sadness":0}]'
)

WINDOW_RUBRIC = WINDOW_BASE + RUBRIC
WINDOW_RUBRIC_FEWSHOT2 = WINDOW_BASE + RUBRIC + FEWSHOT + FEWSHOT2
WINDOW_RUBRIC_FEWSHOT = WINDOW_BASE + RUBRIC + FEWSHOT


# ---- B2: the production live "text tone" prompt (apps/mobile/src/live/localLlm.ts), ported byte-for-byte.
PROD_SYSTEM = (
    "You are a discreet real-time conversation coach whispering to one person "
    "(the coached person) during a live conversation. Reply with ONLY a JSON object, "
    'no prose, no markdown: {"suggestion": string, "tone": {"warmth": 0-100, '
    '"defensiveness": 0-100, "sarcasm": 0-100, "sadness": 0-100, "frustration": 0-100, '
    '"label": string}}. "tone" scores the turn you were given. "suggestion" is ONE '
    "line, 10 words or fewer, in the coached person's own voice — never advice "
    "about the other person, never an instruction to be translated first. "
    "Do not repeat or reword a coaching line already given in the transcript."
)


def prod_user(context, speaker, text):
    """buildPrompt(), other-speaker branch, empathy 50 ("balanced"), no relationship/background."""
    history = "\n".join(f"{s}: {t}" for s, t in context)
    task = (
        "Reply with ONE sentence the coached person could say next to "
        f"{speaker}, verbatim, first person, 10 words or fewer, in a balanced stance."
    )
    return (f"Earlier:\n{history}\n\n" if history else "") + f'Latest turn from {speaker}: "{text}"\n\n{task}'


_MAP = {
    "anger": "frustrated defensive sarcastic angry anger hostile contempt contemptuous irritated annoyed critical "
             "aggressive dismissive frustration defensiveness sarcasm escalating escalation mocking accusatory "
             "exasperated impatient bitter resentful furious mad",
    "sadness": "sad sadness hurt disappointed dejected grieving lonely regretful hopeless melancholy resigned "
               "heartbroken upset",
    "happiness": "warm happy joyful joy excited playful affectionate amused cheerful enthusiastic grateful proud "
                 "loving delighted pleased friendly humorous encouraging supportive relieved optimistic appreciative",
    "fear": "anxious worried afraid scared nervous fearful panicked alarmed apprehensive terrified",
    "disgust": "disgusted disgust repulsed revolted",
}
_WORD2LABEL = {w: lab for lab, words in _MAP.items() for w in words.split()}


def prod_label_to_six(display_label):
    """Pre-registered mapping of server/live_sessions.tone_label() output to the six labels."""
    for w in re.findall(r"[a-z\-]+", (display_label or "").lower()):
        if w in _WORD2LABEL:
            return _WORD2LABEL[w]
    return "neutral"

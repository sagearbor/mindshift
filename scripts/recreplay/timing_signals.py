"""Cheap, explainable WHEN-to-nudge signals from the turn stream.

A ``TimingTracker`` is fed every closed turn of a session in order
(``observe``) and returns that turn's CAUSAL features: only the turn itself
and earlier turns are used, no model, microseconds. ``signals`` turns the
features into named boolean signals with the thresholds of a
``TimingConfig``.

The inputs are what the server already holds for a ``turn_local``: the
turn's times, words, speaker label, the resolved wearer identity
("self" | "other" | "unknown") and the phone's prosody numbers (the
instant-heat number is phone-only today).

RESEARCH TOOLING, not wired into the live pipeline: on the held-out replay
sessions (2026-12-15, scripts/recreplay/timing_eval.py) none of these signals
beat the shipped trigger gate (server/coach_trigger.py), so nothing here
decides a nudge. Kept so the eval can be re-run when more labelled sessions
exist.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

SIGNALS = (
    "wearer_louder",   # a confirmed wearer turn louder than the session so far (the one that held up)
    "wearer_heat_up",  # a confirmed wearer turn whose phone instant-heat is above the session so far
    "heat_up",         # anyone's turn with instant-heat above the session so far
    "cut_in",          # the wearer starts right after an unfinished turn by someone else
    "rapid_exchange",  # many short turns with speaker changes in the last 30 s
    "louder",          # this turn is louder than the session so far (change, not level)
    "escalating",      # loudness rising across the last turns
    "heat_jump",       # the phone's instant-heat number jumped vs the previous turns
    "self_share",      # the wearer did most of the talking in the last 60 s
    "floor_long",      # the wearer has held the floor a while (shorter than the 45 s trigger)
    "sandwich",        # wearer, a short try by someone else, wearer again
    "q_unanswered",    # someone asked a question and the wearer's reply ignores it / is absent
    "repeat",          # the speaker is repeating their own earlier words
)

_WORD = re.compile(r"[A-Za-z0-9_'À-￿]+")
_TERMINAL = re.compile(r"[.!?…][\"')\]]*\s*$")
_QUESTION = re.compile(r"\?\s*$")


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    text: str
    speaker: str
    ident: str = "unknown"            # "self" | "other" | "unknown"
    rms_dbfs: float | None = None
    pitch_hz: float | None = None
    instant_heat: float | None = None


@dataclass(frozen=True)
class TimingConfig:
    wearer_louder_db: float = 3.0
    heat_up: float = 0.2
    cut_in_gap_s: float = 0.4
    rapid_turns: int = 8
    rapid_changes: int = 4
    louder_db: float = 4.0
    escalating_db: float = 3.0
    heat_jump: float = 0.25
    self_share: float = 0.75
    self_share_min_s: float = 20.0
    floor_long_s: float = 20.0
    sandwich_max_s: float = 2.5
    repeat_overlap: float = 0.5


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def _bigrams(ws: list[str]) -> set[tuple[str, str]]:
    return set(zip(ws, ws[1:]))


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


@dataclass
class TimingTracker:
    """Per-session rolling state. ``observe`` once per closed turn, in order."""

    turns: list[Turn] = field(default_factory=list)
    _floor_start: float | None = None
    _pending_q: tuple[float, str] | None = None      # (end time, speaker) of an open question by someone else

    def observe(self, t: Turn) -> dict:
        prev = self.turns[-1] if self.turns else None
        ws = _words(t.text)
        dur = max(0.0, t.end - t.start)
        f: dict = {"dur": round(dur, 3), "words": len(ws), "is_self": t.ident == "self", "is_other": t.ident == "other"}

        # -- turn-taking ---------------------------------------------------
        gap = None if prev is None else t.start - prev.end
        f["gap_prev"] = None if gap is None else round(gap, 3)
        change = prev is not None and prev.speaker != t.speaker
        f["spk_change"] = bool(change)
        prev_unfinished = prev is not None and bool(prev.text.strip()) and not _TERMINAL.search(prev.text)
        f["prev_unfinished"] = bool(prev_unfinished)
        # the wearer comes in fast after someone else's turn (single-channel VAD
        # cannot see overlap itself; a near-zero gap after a speaker change is its trace)
        f["latched"] = bool(change and gap is not None and gap <= 0.4)
        f["cut_in_gap"] = (round(-gap, 3) if (change and t.ident == "self" and gap is not None) else None)
        win30 = [u for u in self.turns if u.end >= t.end - 30.0] + [t]
        f["turns_30"] = len(win30)
        f["changes_30"] = sum(1 for a, b in zip(win30, win30[1:]) if a.speaker != b.speaker)
        f["short_30"] = sum(1 for u in win30 if u.end - u.start < 1.5)
        win60 = [u for u in self.turns if u.end >= t.end - 60.0] + [t]
        self_s = sum(min(u.end, t.end) - max(u.start, t.end - 60.0) for u in win60 if u.ident == "self")
        all_s = sum(min(u.end, t.end) - max(u.start, t.end - 60.0) for u in win60)
        f["self_s_60"] = round(max(0.0, self_s), 2)
        f["self_share_60"] = round(self_s / all_s, 3) if all_s > 0 else None
        # the wearer's continuous floor: broken by >= 2 s of someone else, or a > 3 s pause
        if t.ident == "self":
            if self._floor_start is None or (prev is not None and t.start - prev.end > 3.0):
                self._floor_start = t.start
            f["floor_s"] = round(t.end - self._floor_start, 2)
        else:
            if dur >= 2.0 or t.ident == "unknown":
                self._floor_start = None
            f["floor_s"] = 0.0
        # wearer, a short try by someone else, wearer again
        f["sandwich_s"] = None
        if len(self.turns) >= 2 and t.ident == "self":
            a, b = self.turns[-2], self.turns[-1]
            if a.ident == "self" and b.ident != "self":
                f["sandwich_s"] = round(b.end - b.start, 2)

        # -- change in loudness / pitch / heat, not level -------------------
        hist_rms = [u.rms_dbfs for u in self.turns if u.rms_dbfs is not None]
        spk_rms = [u.rms_dbfs for u in self.turns if u.rms_dbfs is not None and u.speaker == t.speaker]
        f["rms"] = t.rms_dbfs
        f["rms_d_session"] = (round(t.rms_dbfs - _median(hist_rms), 2)
                              if t.rms_dbfs is not None and len(hist_rms) >= 3 else None)
        f["rms_d_speaker"] = (round(t.rms_dbfs - _median(spk_rms), 2)
                              if t.rms_dbfs is not None and len(spk_rms) >= 2 else None)
        f["rms_d_prev"] = (round(t.rms_dbfs - hist_rms[-1], 2) if t.rms_dbfs is not None and hist_rms else None)
        recent = (hist_rms + ([t.rms_dbfs] if t.rms_dbfs is not None else []))[-6:]
        f["rms_slope"] = (round(statistics.fmean(recent[3:]) - statistics.fmean(recent[:3]), 2)
                          if len(recent) == 6 else None)
        spk_pitch = [u.pitch_hz for u in self.turns if u.pitch_hz and u.speaker == t.speaker]
        f["pitch_ratio_speaker"] = (round(t.pitch_hz / _median(spk_pitch), 3)
                                    if t.pitch_hz and len(spk_pitch) >= 2 else None)
        hist_heat = [u.instant_heat for u in self.turns if u.instant_heat is not None]
        f["heat"] = t.instant_heat
        f["heat_d"] = (round(t.instant_heat - statistics.fmean(hist_heat[-3:]), 3)
                       if t.instant_heat is not None and len(hist_heat) >= 3 else None)
        f["heat_d_session"] = (round(t.instant_heat - _median(hist_heat), 3)
                               if t.instant_heat is not None and len(hist_heat) >= 3 else None)
        f["speech_rate"] = round(len(ws) / dur, 2) if dur >= 1.0 else None

        # -- words ------------------------------------------------------------
        is_q = bool(_QUESTION.search(t.text or "")) and len(ws) >= 3
        f["is_question"] = is_q
        # a question from someone else that the wearer's next turn does not take up
        f["q_unanswered"] = False
        if self._pending_q is not None:
            q_end, q_spk = self._pending_q
            if t.end - q_end > 20.0:
                self._pending_q = None
            elif t.ident == "self":
                # the wearer answered with their own question, or with almost nothing
                f["q_unanswered"] = bool(is_q or len(ws) <= 2)
                self._pending_q = None
            elif t.speaker == q_spk and len(ws) >= 3 and not is_q:
                # the asker carried on without an answer
                f["q_unanswered"] = True
                self._pending_q = None
        if is_q and t.ident != "self":
            self._pending_q = (t.end, t.speaker)
        mine = [u for u in self.turns if u.speaker == t.speaker and u.end >= t.start - 120.0]
        bg = _bigrams(ws)
        best = 0.0
        if len(bg) >= 3:
            for u in mine[-6:]:
                ub = _bigrams(_words(u.text))
                if len(ub) >= 3:
                    best = max(best, len(bg & ub) / min(len(bg), len(ub)))
        f["repeat_overlap"] = round(best, 3)

        self.turns.append(t)
        if len(self.turns) > 400:
            del self.turns[:200]
        return f


def signals(f: dict, cfg: TimingConfig | None = None) -> tuple[str, ...]:
    """The named signals that hold for a turn's features."""
    c = cfg or TimingConfig()
    out: list[str] = []

    def ge(key: str, thr: float) -> bool:
        v = f.get(key)
        return v is not None and v >= thr

    if f.get("is_self") and ge("rms_d_session", c.wearer_louder_db):
        out.append("wearer_louder")
    if ge("heat_d_session", c.heat_up):
        out.append("heat_up")
        if f.get("is_self"):
            out.append("wearer_heat_up")
    if f.get("is_self") and f.get("spk_change") and f.get("gap_prev") is not None \
            and f["gap_prev"] <= c.cut_in_gap_s and f.get("prev_unfinished"):
        out.append("cut_in")
    if ge("turns_30", c.rapid_turns) and ge("changes_30", c.rapid_changes):
        out.append("rapid_exchange")
    if ge("rms_d_session", c.louder_db):
        out.append("louder")
    if ge("rms_slope", c.escalating_db):
        out.append("escalating")
    if ge("heat_d", c.heat_jump):
        out.append("heat_jump")
    if ge("self_share_60", c.self_share) and ge("self_s_60", c.self_share_min_s):
        out.append("self_share")
    if ge("floor_s", c.floor_long_s):
        out.append("floor_long")
    if f.get("sandwich_s") is not None and f["sandwich_s"] <= c.sandwich_max_s:
        out.append("sandwich")
    if f.get("q_unanswered"):
        out.append("q_unanswered")
    if ge("repeat_overlap", c.repeat_overlap):
        out.append("repeat")
    return tuple(out)

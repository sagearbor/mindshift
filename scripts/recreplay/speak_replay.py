#!/usr/bin/env python3
"""speak_replay.py - re-run the coach's SPEAK GATE over stored line streams, offline.

The speak gate (server/coach_gate.SpeakGate) is deterministic given the lines
the coach wrote, so "which lines would be voiced under policy X" needs no
model call: take the lines of any scorecard run and replay the timing rules.

    python scripts/coach_scorecard.py --keep-bundles --out tmp/x ...      # any replay
    python scripts/recreplay/speak_replay.py tmp/x/bundles                # shipped vs candidates
    python scripts/recreplay/speak_replay.py tmp/x/bundles --policy hold:6 --policy preempt:90:85:20

Policies (ANALYSIS ONLY - none of this is wired into the live pipeline):

* ``off``     - the shipped gate: first eligible line takes the slot, then
  ``min_gap_s`` of silence. ``replay_speak(..., best=BestLine())`` reproduces
  ``SpeakGate.passes`` exactly (pinned by a test).
* ``hold``    - an eligible line below ``hold_below`` waits until ``hold_s``
  after the end of the turn it answers; a strictly more important eligible
  line that ARRIVES before that deadline takes the slot. Voiced lines stay
  >= min-gap apart and first-come is count-maximal under that rule, so hold
  can never voice more lines than the shipped gate. Cost: delay.
* ``preempt`` - a line >= ``preempt_min`` may be voiced inside the gap when
  the previous voiced line was below ``preempt_prev_below`` and at least
  ``preempt_gap_s`` old; the borrowed slot is paid back (the next ordinary
  line needs 2 x min-gap from the line pre-empted over; no chaining). The
  long-run rate stays <= 1 per min-gap but two lines CAN land 20 s apart.

Result of the 2026-12-15 evaluation (tmp/overnight-20261215/speak-gate):
on 27 held-out real recordings neither policy changed which lines are
voiced in a way that scored better; see that report before wiring either.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "server") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "server"))

_BEST_MODES = ("off", "hold", "preempt", "hold+preempt")


@dataclass(frozen=True)
class BestLine:
    mode: str = "off"
    hold_s: float = 4.0
    hold_below: int = 90
    preempt_min: int = 90
    preempt_prev_below: int = 85
    preempt_gap_s: float = 20.0

    @property
    def holds(self) -> bool:
        return "hold" in self.mode

    @property
    def preempts(self) -> bool:
        return "preempt" in self.mode


@dataclass(frozen=True)
class GateLine:
    """One coach line as the gate sees it. ``eligible`` = it passed every
    check except the gap (importance after the unknown cap, substantive turn,
    interject slider, verifier). ``arrive_s`` = when the line exists (turn
    end + model latency); defaults to the turn end."""
    turn_end_s: float
    importance: int
    eligible: bool = True
    arrive_s: float | None = None


@dataclass(frozen=True)
class SpeakDecision:
    speak: bool
    why: str
    heard_s: float | None = None


class SpeakSlots:
    """The gap / pre-empt bookkeeping for one session (session seconds).
    Pure state machine: no clock, no I/O."""

    def __init__(self, min_gap_s: float, best: BestLine):
        self.min_gap_s = float(min_gap_s)
        self.best = best
        self.last_s: float | None = None        # gap reference of the last voiced line
        self.last_importance: int = 0
        self.next_ok_s: float | None = None     # earliest time for an ordinary line
        self.last_was_preempt = False

    def gap_open(self, now_s: float) -> bool:
        return self.next_ok_s is None or now_s >= self.next_ok_s

    def can_preempt(self, now_s: float, importance: int) -> bool:
        b = self.best
        return (
            b.preempts and self.last_s is not None and not self.last_was_preempt
            and int(importance) >= b.preempt_min and self.last_importance < b.preempt_prev_below
            and now_s - self.last_s >= b.preempt_gap_s
        )

    def mark(self, at_s: float, importance: int, *, preempt: bool = False) -> None:
        if preempt:
            # pay the borrowed slot back: 2 x gap from the line pre-empted over
            self.next_ok_s = (self.last_s if self.last_s is not None else at_s) + 2 * self.min_gap_s
        else:
            self.next_ok_s = at_s + self.min_gap_s
        self.last_s, self.last_importance, self.last_was_preempt = at_s, int(importance), preempt


def replay_speak(lines: list[GateLine], *, min_gap_s: float, best: BestLine) -> list[SpeakDecision]:
    """Which lines are voiced, in stream order (sorted by ``turn_end_s``).
    ``best.mode == "off"`` reproduces ``coach_gate.SpeakGate.passes`` exactly."""
    slots = SpeakSlots(min_gap_s, best)
    out: list[SpeakDecision | None] = [None] * len(lines)
    held: tuple[int, float] | None = None  # (index, deadline)

    def flush(now: float | None) -> None:
        nonlocal held
        if held is None:
            return
        i, deadline = held
        if now is not None and now <= deadline:
            return
        slots.mark(deadline, lines[i].importance)
        out[i] = SpeakDecision(True, "pass_held", deadline)
        held = None

    for i, ln in enumerate(lines):
        arrive = float(ln.arrive_s if ln.arrive_s is not None else ln.turn_end_s)
        now = float(ln.turn_end_s)
        flush(arrive)
        if not ln.eligible:
            out[i] = SpeakDecision(False, "ineligible")
            continue
        if held is not None:
            j, deadline = held
            if int(ln.importance) <= int(lines[j].importance):
                out[i] = SpeakDecision(False, "held_better")
                continue
            out[j] = SpeakDecision(False, "outranked")
            if int(ln.importance) >= best.hold_below:
                held = None
                slots.mark(now, ln.importance)
                out[i] = SpeakDecision(True, "pass", arrive)
            else:
                held = (i, deadline)  # same deadline: the delay stays bounded
            continue
        if not slots.gap_open(now):
            if slots.can_preempt(now, ln.importance):
                slots.mark(now, ln.importance, preempt=True)
                out[i] = SpeakDecision(True, "pass_preempt", arrive)
            else:
                out[i] = SpeakDecision(False, "gap")
            continue
        if best.holds and int(ln.importance) < best.hold_below:
            held = (i, max(arrive, now + best.hold_s))
            continue
        slots.mark(now, ln.importance)
        out[i] = SpeakDecision(True, "pass", arrive)
    flush(None)
    return out  # type: ignore[return-value]


def hindsight_best(lines: list[GateLine], *, min_gap_s: float, max_lines: int | None = None) -> set[int]:
    """Ceiling, not a policy: with the whole stream known in advance, the set
    of eligible lines with the highest total importance such that every pair
    is >= ``min_gap_s`` apart and at most ``max_lines`` are chosen."""
    el = [(i, ln) for i, ln in enumerate(lines) if ln.eligible]
    n = len(el)
    cap = n if max_lines is None else max_lines

    @functools.lru_cache(None)
    def go(j: int, k: int) -> tuple[int, tuple[int, ...]]:
        if j >= n or k <= 0:
            return 0, ()
        skip = go(j + 1, k)
        nxt = j + 1
        while nxt < n and el[nxt][1].turn_end_s - el[j][1].turn_end_s < min_gap_s:
            nxt += 1
        s, chosen = go(nxt, k - 1)
        take = (s + int(el[j][1].importance), (el[j][0],) + chosen)
        return take if take[0] > skip[0] else skip

    return set(go(0, cap)[1])


def contention(lines: list[GateLine], *, min_gap_s: float) -> dict:
    """How much the first-come rule costs on one stream: eligible lines muted
    by the gap, and how many of those OUTRANK the line holding the slot (and
    how long after it they came)."""
    dec = replay_speak(lines, min_gap_s=min_gap_s, best=BestLine())
    out = {"lines": len(lines), "eligible": 0, "spoken": 0, "gap_muted": 0, "outranked": 0, "outranked_lag_s": []}
    holder: GateLine | None = None
    for ln, d in zip(lines, dec):
        out["eligible"] += bool(ln.eligible)
        if d.speak:
            out["spoken"] += 1
            holder = ln
        elif d.why == "gap" and holder is not None:
            out["gap_muted"] += 1
            if int(ln.importance) > int(holder.importance):
                out["outranked"] += 1
                out["outranked_lag_s"].append(round(ln.turn_end_s - holder.turn_end_s, 1))
    return out


def lines_from_bundle(bundle: dict, *, latency_s: float = 1.6) -> list[GateLine]:
    """The coach lines of one scorecard replay bundle as gate input.
    Eligibility = every SpeakGate check except the gap, from the environment's
    gate settings. ``latency_s`` stands in for the model's answer time (a
    faster-than-real-time replay has no usable arrival clock)."""
    import coach_gate

    gate = coach_gate.SpeakGate.from_env()
    sent = {s["turn"].get("turn_uid"): s["turn"] for s in (bundle.get("server") or {}).get("sent", [])
            if (s.get("turn") or {}).get("type") == "turn_local"}
    out = []
    for ln in (bundle.get("score") or {}).get("lines") or []:
        if ln.get("source") != "server" or ln.get("kind") not in ("response", "nudge") or ln.get("importance") is None:
            continue
        turn = sent.get(ln.get("turn_uid"))
        if not turn:
            continue
        end = float(turn["end_time"])
        ok, _why = gate.passes(
            int(ln["importance"]), wearer_unknown=turn.get("is_self") is None, turn_text=turn.get("text") or "",
            turn_duration_s=max(0.0, end - float(turn["start_time"])), now_s=end, last_spoken_s=None,
        )
        out.append(GateLine(turn_end_s=end, importance=int(ln["importance"]), eligible=ok, arrive_s=end + latency_s))
    return sorted(out, key=lambda g: g.turn_end_s)


def parse_policy(spec: str) -> BestLine:
    """"off" | "hold[:seconds[:below]]" | "preempt[:min[:prev_below[:gap_s]]]"."""
    name, *args = spec.split(":")
    nums = [float(a) for a in args]
    if name == "off":
        return BestLine()
    if name == "hold":
        d = BestLine(mode="hold")
        return BestLine(mode="hold", hold_s=nums[0] if nums else d.hold_s,
                        hold_below=int(nums[1]) if len(nums) > 1 else d.hold_below)
    if name == "preempt":
        d = BestLine(mode="preempt")
        return BestLine(mode="preempt", preempt_min=int(nums[0]) if nums else d.preempt_min,
                        preempt_prev_below=int(nums[1]) if len(nums) > 1 else d.preempt_prev_below,
                        preempt_gap_s=nums[2] if len(nums) > 2 else d.preempt_gap_s)
    raise ValueError(f"unknown policy {spec!r}")


def summarize(streams: dict[str, tuple[list[GateLine], float]], policies: dict[str, BestLine], *, min_gap_s: float) -> dict:
    """Pooled numbers per policy over {name: (lines, duration_s)}."""
    minutes = sum(d for _, d in streams.values()) / 60.0
    out: dict = {"recordings": len(streams), "minutes": round(minutes, 1), "policies": {}, "contention": {}}
    con = [contention(ls, min_gap_s=min_gap_s) for ls, _ in streams.values()]
    lags = sorted(x for c in con for x in c["outranked_lag_s"])
    out["contention"] = {k: sum(c[k] for c in con) for k in ("lines", "eligible", "spoken", "gap_muted", "outranked")}
    out["contention"]["outranked_lag_s"] = lags
    rows: dict[str, list[tuple[int, int, float]]] = {}
    for name, best in policies.items():
        rows[name] = []
        for ls, _dur in streams.values():
            dec = replay_speak(ls, min_gap_s=min_gap_s, best=best)
            sp = [(ln, d) for ln, d in zip(ls, dec) if d.speak]
            rows[name].append((len(sp), sum(ln.importance for ln, _ in sp),
                               sum(d.heard_s - (ln.arrive_s or ln.turn_end_s) for ln, d in sp)))
    rows["hindsight (ceiling)"] = []
    for (ls, _dur), base in zip(streams.values(), rows.get("off") or rows[next(iter(rows))]):
        pick = hindsight_best(ls, min_gap_s=min_gap_s, max_lines=base[0])
        rows["hindsight (ceiling)"].append((len(pick), sum(ls[i].importance for i in pick), 0.0))
    for name, rs in rows.items():
        n = sum(r[0] for r in rs)
        out["policies"][name] = {
            "spoken": n, "per_10min": round(10 * n / minutes, 2) if minutes else None,
            "mean_importance": round(sum(r[1] for r in rs) / n, 2) if n else None,
            "mean_delay_s": round(sum(r[2] for r in rs) / n, 2) if n else None,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", type=Path, help="a scorecard run's bundles/ directory (coach_scorecard.py --keep-bundles)")
    ap.add_argument("--policy", action="append", default=[], help="repeatable; default: hold:4 and preempt:90:85:20")
    ap.add_argument("--min-gap-s", type=float, default=60.0)
    ap.add_argument("--json", type=Path, help="also write the summary here")
    args = ap.parse_args(argv)
    streams = {}
    for f in sorted(args.bundles.glob("*.json")):
        b = json.loads(f.read_text())
        streams[b.get("name") or f.stem] = (lines_from_bundle(b), float((b.get("audio") or {}).get("duration_s") or 0.0))
    if not streams:
        print(f"no bundles in {args.bundles}", file=sys.stderr)
        return 1
    policies = {"off": BestLine()}
    for spec in args.policy or ["hold:4", "preempt:90:85:20"]:
        policies[spec] = parse_policy(spec)
    s = summarize(streams, policies, min_gap_s=args.min_gap_s)
    c = s["contention"]
    print(f"{s['recordings']} recordings, {s['minutes']} min: {c['lines']} lines, {c['eligible']} eligible, "
          f"{c['spoken']} spoken first-come, {c['gap_muted']} muted by the gap, {c['outranked']} of those outrank "
          f"the line holding the slot (seconds after it: {c['outranked_lag_s']})")
    for name, p in s["policies"].items():
        print(f"  {name:22s} spoken {p['spoken']:3d}  per 10 min {p['per_10min']}  mean importance {p['mean_importance']}  "
              f"mean delay {p['mean_delay_s']} s")
    if args.json:
        args.json.write_text(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

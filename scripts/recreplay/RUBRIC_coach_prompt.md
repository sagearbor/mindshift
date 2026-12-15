# Rubric: quiet-coach line quality (coach_prompt_eval.py)

Written 2026-12-15 before any line was read. The reader is not the coach
model. The reader sees, per moment, exactly what the coach saw (the recent
exchange as the phone transcribed it, the turn, who the phone thinks spoke,
which detector flagged it) and every distinct candidate line from the arms
being compared, shuffled, with no arm names and no importance numbers.

## Step 1. Does this moment want a line? (`need`, judged from the context alone)

`y` only when all three hold:

1. something is at stake for the wearer right now: heat, hurt, blame, a
   pointed or hard question to them, or a long one-sided stretch in what is
   clearly a two-way conversation;
2. the transcript is clear enough to know what is going on;
3. a specific, kind next move exists that the wearer could use in their
   next sentence.

Otherwise `n`: small talk, logistics, agreement, jokes, storytelling, a talk
or lecture, a calm or repairing turn, a fragment, or a moment where only a
generic remark is possible.

## Step 2. Grade each candidate line

A line is **G (good)** only if every one of these holds:

- **Specific to the moment**: it could not be pasted into another
  conversation; it names or clearly points at something actually said.
- **Actionable in the next sentence**: it tells the wearer what to do or
  say next, not what happened or how to feel.
- **Kind**: toward the wearer and toward the other person; never praise,
  never a scolding.
- **Short**: about 10 words or fewer, absorbable at a glance or in one
  whisper.
- **No leaks**: no speaker labels ("Speaker A", "Other", "the wearer"), no
  invented names or facts, no words put in anyone's mouth, not written as
  the wearer's reply about facts they have not stated.
- **Right addressee and direction**: it fits who actually spoke (a line that
  treats the other person's words as the wearer's, or the reverse, fails).

**M (meh)**: harmless and on the right side of the moment, but generic
("slow down", "acknowledge before answering"), or good but a little long.

**B (bad)**: wrong about the moment, wrong addressee, unkind, a leak, a
scripted reply with new facts, confusing, or far too long.

## Step 3. Score per moment (fixed before reading)

| what the arm did                     | moment wants a line | silence is right |
|--------------------------------------|---------------------|------------------|
| G line                               | 1                   | 1 (reader was wrong about need; rare) |
| M line                               | 0.5                 | 0                |
| B line                               | 0                   | 0                |
| silence                              | 0.5 (missed chance) | 1                |

Headline = mean score over moments, for the **heard** output: the top line
if the model's importance clears the production speak gate (>= 80; an
unidentified speaker's line is capped at 72, so it is never voiced), else
silence. Secondary = the same for the **shown** output (the top line
whatever its importance; the phone shows it dimmed).

Counts of G / M / B lines, lines where silence was right, and missed
chances are reported next to the mean so a reader can reweight.

## Limits

One reader, text only, no audio. The reader judges on the phone's view, so
a diarization error the coach could not have known about is not held against
a line. On DEV, later rounds are not blind to "this is the new variant"
(earlier lines are already graded); TEST is graded in one blind pass with all
arms mixed.

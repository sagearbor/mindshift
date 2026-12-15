# Wearer identity: cluster-level and fused decision rules (2026-12-15) - result: NOT A WIN

Follow-up to `2026-11-05-wearer-identity-rule.md` (PR #216). Question: can a smarter decision
(cluster-level voting, session-relative matching, a fused score) find more of the wearer's turns
than the shipped per-turn rule without losing precision? $0 spend, no model calls.

Reproduce: `scripts/wearer_identity_bench.py` (reads the cached ECAPA turn embeddings of the
2026-10-10 voice bench under `tmp/recordings/fable_voice/cache`; free, offline).

## Data and split

A trial = one conversation x one speaker taken as the wearer, enrolled from their first 30 s of
clean speech; every later turn of anyone is a test turn (ground-truth boundaries).

| split | conversations | trials | corpora |
|---|---|---|---|
| DEV (tuned on) | 17 | 48 | AMI ES/IS, CHiME-6 S02 |
| TEST (one look) | 25 | 69 | AMI TS, CHiME-6 S09, even SBCSAE - the set behind the "29 %" figure |
| second untouched set | 12 | 29 | odd SBCSAE (evaluation-only corpus, never tuned on) |

## Held-out TEST (95 % bootstrap interval over conversations)

| rule | turn recall | precision | false-self | recall, seconds | delta recall vs shipped | delta precision |
|---|---|---|---|---|---|---|
| shipped: cosine to print >= 0.60 | 0.290 [0.230, 0.352] | 0.932 [0.881, 0.968] | 0.97 % | 0.631 | - | - |
| bar 0.57 | 0.327 | 0.915 | 1.40 % | 0.665 | +0.029 to +0.045 | -0.030 to -0.006 |
| relative session match (`sessionAdapt` + `otherMargin` 0.15) | 0.338 [0.259, 0.417] | 0.895 [0.823, 0.945] | 1.81 % | 0.666 | +0.028 to +0.068 | -0.059 to -0.019 |
| relative session match, strict (margin 0.30, turns >= 1.5 s) | 0.299 | 0.932 | 1.01 % | 0.636 | +0.003 to +0.019 | -0.004 to +0.003 |
| fused score (gradient-boosted trees, 9 causal features) | 0.316 [0.259, 0.377] | 0.939 [0.898, 0.967] | 0.94 % | 0.645 | +0.012 to +0.042 | -0.010 to +0.031 |

Acceptance from the 2026-11-05 plan (turn recall >= 0.50 at false-self <= 2.5 %): missed by
16-18 points by every rule.

## Reading

* The relative session match buys recall with precision, at about the same exchange rate as
  lowering the bar to 0.57. It is not a win and stays OFF.
* The fused score is the only rule that raises recall with precision unchanged, by 2.6 points.
  It was not ported to the phone (150 trees for 2.6 points).
* Why: on DEV, scoring each turn against PERFECT in-session speaker centroids (true speaker
  labels, non-causal) moves AUC only 0.731 -> 0.770 and recall at 2 % false-self 0.266 -> 0.271.
  The limit is the embedding of short and overlapped turns (41 % of wearer turns < 1.5 s, AUC 0.63;
  only 22 % of DEV wearer turns are free of overlap, where AUC is 0.91), not the decision rule.
  Averaging ECAPA with CAM++ changed nothing (AUC 0.735).
* Deepgram speaker labels (cached, 14 five-minute recordings, wearer label picked offline from the
  pooled voiceprint): 177/203 wearer turns (0.87) but 177/347 precision (0.51) - it merges
  several people into one label. Not the live local-first path.

## Full phone replay (`identity_eval.py`: real segmenter, 5-minute recordings, held-out voiceprints)

Settings frozen on the embedding bench (`sessionAdapt` 0.7 / 3 s / 2 turns / 0.4 / 0.4, `otherMargin` 0.15); one run per split.

| split | rule | wearer turns found | precision | false-self |
|---|---|---|---|---|
| DEV, 5 recordings | shipped | 22/46 = 0.478 | 22/39 = 0.564 | 17/194 = 8.8 % |
| DEV, 5 recordings | relative session match | 30/46 = 0.652 | 30/48 = 0.625 | 18/194 = 9.3 % |
| held-out, 9 recordings | shipped | 54/140 = 0.386 | 54/63 = 0.857 | 9/197 = 4.6 % |
| held-out, 9 recordings | relative session match | 54/140 = 0.386 | 54/63 = 0.857 | 9/197 = 4.6 % |

The DEV gain (+8 turns, +1 false) did not carry over: on held-out one turn was gained and one lost
(bootstrap delta recall -0.014 to +0.032). The shipped baselines reproduce PR #216's DEV row exactly;
held-out turn recall is 0.386 here and in the stored October run, not the 0.329 written in the
2026-11-05 note.

## Not testable on this data

Loudness / near-field cues, first-person and addressed-by-name cues, speaking-time priors and an
LLM tie-breaker on the transcript: the "wearer" of every corpus item is a speaker chosen by the
harness (often BY talk time or interruptions, so a talk-time prior would leak the label) and the
audio is a shared or summed microphone. Nothing in sound or words marks the phone holder.
Needed: about ten 10-minute real phone/watch sessions with the wearer marked.

## What ships

* `speakerId.ts`: `sessionAdapt.otherMargin` (opt-in, OFF): a session-print match must also beat
  every other session voice cluster by the margin. Default behaviour unchanged.
* `scripts/wearer_identity_bench.py` + `tests/test_wearer_identity_bench.py`.

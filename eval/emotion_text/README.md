# Transcript emotion study (2026-12-15)

Question: can the server name a turn's emotion from the words better than the short prompt in
`eval/emotion_fusion/run_text_llm.py` (67.8% on MELD test), and better than what ships today?

Shipped code under test: `server/text_emotion.py` (prompt, windowing, neutral rule). The eval imports
the prompt from there, so the scored text and the server text are the same bytes.

| System, MELD test (n=1,615 lines, 194 dialogues, claude-haiku-5-5) | Accuracy | Macro-F1 |
|---|---|---|
| Always neutral | 53.8% | 0.117 |
| Shipped live tone prompt (`localLlm.ts`) + `tone_label()` + fixed mapping to six labels | 43.0% | 0.304 |
| Short prompt, up to 3 earlier turns (fusion lane run) | 67.8% | 0.481 |
| `server/text_emotion.py` (window of turns, rubric, invented examples, neutral rule 0.6) | 69.5% | 0.539 |

Paired, resampling dialogues: new minus short prompt = +1.7 accuracy points (95% interval -0.3 to +3.8,
includes zero), +0.057 macro-F1 (+0.018 to +0.096). New minus shipped tone prompt = +26.6 points
(+23.2 to +30.0). After the fact, the short prompt with a neutral rule of 0.5 scores 70.1% / 0.532:
the neutral rule carries most of the gain.

Caveats: MELD is the sitcom Friends (the model may know it; dev and test are the same show; 54% neutral,
real talk is calmer). No second human-labelled natural transcript set was on disk for a robustness check.
`PREREG.md` was written before any score; its ship rule (beat both baselines on accuracy) was met only
against the shipped prompt, so the server code is default-OFF (`MINDSHIFT_TEXT_EMOTION`).

Reproduce (MELD csvs live under the gitignored `tmp/overnight-20261215/`; GPL-3.0, evaluation only):

    python -m eval.emotion_text.run win_rubric_fs dev  <out_dir>
    python -m eval.emotion_text.run win_rubric_fs test <out_dir>
    python -m eval.emotion_text.run prod test <out_dir>
    python -m eval.emotion_text.analyze <out_dir> win_rubric_fs 0.6
    python -m eval.emotion_text.build_report <out_dir> <pr url>

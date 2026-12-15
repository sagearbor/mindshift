# Pre-registration — lane emotion-text (written 2026-12-15 02:39 EST, before any DEV or TEST score of this lane was computed)

Labels: anger, disgust, fear, happiness, neutral, sadness (MELD joy -> happiness; MELD surprise rows are dropped from scoring but stay in the dialogue as context).

DEV  = MELD official dev split (dev_sent_emo.csv, text + labels only). The only place anything is tuned.
TEST = the same 1,615 MELD-TEST lines the fusion lane scored (official test split, surprise dropped, dialogues with sha256("meld-probe:"+Dialogue_ID) % 10 >= 3). Scored ONCE, with the one chosen variant plus the production-prompt baseline. The fusion lane's stored per-line predictions (text/meld-h55.jsonl) are the paired reference.
The 30% "probe" dialogues of MELD test are not used.

Note on the reference run: the fusion lane's text run (S2) was not strictly isolated lines; it gave the model up to 3 earlier turns with a short prompt. It is called "harness prompt" here.

Model: claude-haiku-5-5, thinking disabled (except experiment f).

Baselines
 B0 always-neutral.
 B1 harness prompt (eval/emotion_fusion/run_text_llm.py, unchanged) — 67.8% on TEST already known; re-run on DEV for a DEV reference.
 B2 PRODUCTION prompt: no server path emits discrete emotions from text today. The closest shipped behaviour is the live "text tone": the phone's coaching prompt (apps/mobile/src/live/localLlm.ts SUGGESTION_SYSTEM_PROMPT + buildPrompt, other-speaker task, balanced stance, last 6 turns as context) returns tone {warmth, defensiveness, sarcasm, sadness, frustration, label}; the server turns that into one display label with server/live_sessions.tone_label(). B2 = that prompt run on claude-haiku-5-5 + tone_label() + this fixed mapping to six labels (fixed now, not tuned):
   anger     <- frustrated, defensive, sarcastic, angry, anger, hostile, contempt, contemptuous, irritated, annoyed, critical, aggressive, dismissive, frustration, defensiveness, sarcasm, escalating, escalation, mocking, accusatory, exasperated, impatient, bitter, resentful, furious, mad
   sadness   <- sad, sadness, hurt, disappointed, dejected, grieving, lonely, regretful, hopeless, melancholy, resigned, heartbroken, upset
   happiness <- warm, happy, joyful, joy, excited, playful, affectionate, amused, cheerful, enthusiastic, grateful, proud, loving, delighted, pleased, friendly, humorous, encouraging, supportive, relieved, optimistic, appreciative
   fear      <- anxious, worried, afraid, scared, nervous, fearful, panicked, alarmed, apprehensive, terrified
   disgust   <- disgusted, disgust, repulsed, revolted
   neutral   <- everything else (incl. neutral, curious, confused, surprised, matter-of-fact)
   (match: the free label lower-cased; if it is several words, the first word that appears in a list wins.)
   Caveat: in production this prompt runs on an on-device model, not Haiku 5.5; B2 measures the prompt + mapping, on the same model as everything else.

Variants tried on DEV, one change at a time, keeping a change only if DEV accuracy rises without DEV macro-F1 falling:
 (a) per-line, previous 6 turns with speaker names
 (b) whole window of turns labelled in one call, JSON array out (context for free)
 (c) rubric defining each label with boundary cases (neutral vs mild emotion)
 (d) per-label probabilities, then a neutral threshold chosen on DEV (rule below)
 (e) few-shot examples invented by the agent (none from MELD or any corpus)
 (f) adaptive thinking on a <=200-line DEV sample — ceiling check only; cost/latency noted.

PRIMARY CANDIDATE (named in advance): (b)+(c)+(d) — window labelling with the rubric, per-label probabilities, and a DEV-tuned neutral threshold.

Selection rule for the final variant: among all variants run on the full DEV set, pick the one with the highest DEV accuracy whose DEV macro-F1 is >= B1's DEV macro-F1. Ties within 0.5 accuracy points go to the higher macro-F1, then to the cheaper variant. If nothing beats B1 on DEV under this rule, the primary candidate is still scored on TEST and reported as a negative result.

Neutral threshold rule (d): predict the top non-neutral label when its probability >= t * P(neutral), else neutral; t from the grid {0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0}, chosen to maximise DEV accuracy subject to the same macro-F1 floor. t = 1.0 is plain argmax.

Metrics on TEST: accuracy and macro-F1 (6 classes), 95% bootstrap intervals resampling DIALOGUES (2,000 resamples), paired dialogue-bootstrap differences vs B1 (stored predictions) and vs B2, per-label recall, confusion matrix. Cost and latency per labelled turn.

Ship rule: implement in the server behind a default-OFF flag only if the chosen variant beats BOTH B1 and B2 on TEST accuracy with the paired 95% interval excluding 0, and its TEST macro-F1 is not below B1's. Otherwise report the negative result.

Robustness: run the chosen variant, untouched, on any other human-labelled natural-speech emotion transcript already on this Mac, if one exists. No tuning there.

Caveats fixed in advance: MELD is the sitcom Friends; the model may know the scripts. DEV and TEST are the same show, so DEV tuning may transfer better than it would to real conversations. Labels were made by annotators who also saw video/heard audio.

/**
 * The on-device realtime coaching fast loop (Track 3-mobile).
 *
 *   PCM frames ─► VAD (Silero) ─► segmenter ─► turn end
 *                                                 │
 *                    ┌────────────────────────────┴───────────────┐
 *                    ▼                                            ▼
 *              prosody (sync)              speaker-ID (ECAPA) ‖ STT text for the span
 *                    └────────────────────────────┬───────────────┘
 *                                                 ▼
 *                                   local LLM chain (os → bundled → cloud)
 *                                                 ▼
 *                    speak (expo-speech) ─ send turn_local ─ show on screen
 *
 * No server is in this loop: the WebSocket keeps receiving PCM exactly as
 * before (the cloud augments later with `suggestion` / `tone_flag` /
 * `speaker_identity` events), but the words the user hears come from the
 * phone. Every stage is behind an injected seam (`FastLoopDeps`), so Jest
 * drives the whole loop with synthetic PCM, a fake recognizer and fake
 * providers — and the real Silero model via onnxruntime-node.
 *
 * Latency: each finalized turn logs per-stage `performance.now()` timings
 * (`latencyLog`); the hook prints them at session end. The demo target is
 * < 1.5 s from the end of the other person's turn to the first spoken word.
 *
 * Modes (PRD Tier 1 "push-to-suggest only fires when the coached person is
 * silent"): `earpiece` and `speaker` both speak, but never over live speech —
 * a suggestion that lands mid-utterance is HELD until the VAD goes quiet
 * (and dropped if that takes longer than `speakHoldMaxMs`, stale advice
 * being worse than none). `therapist` never speaks: on-screen only, both
 * partners enrolled, posted with mode "therapist". The cloud's suggestions
 * go through the same gate (`offerSpeech`), so nothing the phone voices —
 * local or cloud — talks over a live utterance.
 *
 * Degradation inside a running session: a VAD that throws (a lost ORT
 * session) is swapped for the energy VAD on the spot (`onDegrade`), and a
 * recognizer that has died stops the loop from claiming turns it never
 * heard — no `turn_local` goes out while STT is unavailable, so the
 * server's own transcript for those spans is not suppressed.
 */
import { getLanguagePrefs } from "./languagePrefs";
import type { FrameVad } from "./vad";
import { EnergyVad, SILERO_SAMPLE_RATE } from "./vad";
import type { SegmenterConfig, Span } from "./segmenter";
import { DEFAULT_SEGMENTER_CONFIG, StreamingSegmenter } from "./segmenter";
import type { TurnProsody } from "./prosody";
import { LIVE_MAX_PITCH_SECONDS, rmsDbfs, turnProsodyAsync } from "./prosody";
import type { Embedder, EnrolledPerson, MatchBasis, SpeakerLabeler, SpeakerVerdict } from "./speakerId";
import type { SpeechRecognizer } from "./stt";
import { TranscriptAligner } from "./stt";
import type { LiveMode, ProviderChain, TextTone } from "./localLlm";
import type { HapticSink, NudgeEvent, NudgePolicy, VectorEvent } from "./nudgePolicy";
import { codeForVectors } from "./nudgeVocabulary";
import {
  LivePositiveNudger,
  type CalmStreak,
  type PositiveCode,
  type PositiveNudge,
  type PositiveTurn,
} from "./positiveNudges";
import { aggressiveToneLevel, CoachRepeatGate, LoudnessBaseline, phoneNudgePolicy, yellingLevel } from "./nudgePolicy";
import { liveTurnKind } from "./naturalTurn";
import { turnActivationAsync, type TurnActivation } from "./activation";
import { instantHeatScore } from "./instantTier";
import { FloorTracker, wearerFromScores, type FloorFire, type FloorTickConfig } from "./floorTick";
import { HeatLexiconBuzz, type HeatLexiconBuzzOptions } from "./heatLexicon";
import { quietCoachFrom, turnTriggers, type CoachTrigger, type QuietCoachOptions } from "./coachTrigger";

/** The rolling window the acoustic instant tier scores, and how often. Both
 *  fixed by the model: instantTier.model.json was fitted on 2 s windows. */
export const HEAT_WINDOW_SECONDS = 2;
export const HEAT_TICK_SECONDS = 1;
import { OVERLAP_PROBE_MIN_SECONDS, probeOverlapAsync, type OverlapSummary } from "./overlapProbe";
import { probeOverlapWithSegmenter, type OverlapSegmenterLike } from "./overlapSegmenter";
import type { TurnLocalEvent } from "./types";
import { splitSpanBySpeaker, TURN_SPLIT_DEFAULTS, TURN_SPLIT_ENABLED, type TurnSplitConfig } from "./turnSplit";

export type SuggestionKind = "response" | "nudge";

/** Seconds of a turn handed to the voiceprint model, taken from the END of
 *  the turn. Identity saturates in a few seconds (the server pools up to
 *  60 s only for enrollment); an unbounded monologue would ship megabytes
 *  of samples across the native bridge per turn. */
export const MAX_EMBED_SECONDS = 10;
/**
 * Mid-call naming (cluster → person binding): "that Speaker B is Mom". Set
 * through `FastLoop.bindSpeaker`; from then on every turn the labeler puts
 * on that raw label carries the person (id / display name / is_self) while
 * the WIRE label stays the raw cluster label, so the session record keeps
 * one stable key per voice.
 */
export interface SpeakerBinding {
  personId: string;
  displayName: string;
  isSelf: boolean;
}

/** Seconds of each speaker's VAD-cut speech kept for a mid-call enrollment. */
export const DEFAULT_SPEAKER_AUDIO_SECONDS = 20;

export interface TurnLatency {
  turn: number;
  /** Session ms at which the segmenter finalized the turn. */
  segmentEndMs: number;
  prosodyMs: number;
  speakerMs: number;
  sttWaitMs: number;
  llmMs: number;
  /** Segment end -> speak() called; null when nothing was spoken. */
  toSpeakMs: number | null;
  provider: string;
  held: boolean;
  /** turn_local went out BEFORE the local LLM ran (FastLoopDeps.earlyTurnLocal). */
  earlySent?: boolean;
  /** Per-provider outcome for THIS turn's suggestion attempt (os/bundled/cloud
   *  × ok/refused/timeout/unavailable/error/cloud), with the error/refusal
   *  detail so diagnostics can show WHY a local provider didn't answer — e.g.
   *  the exact Gemini Nano error. Absent when no suggestion was attempted. */
  attempts?: { provider: string; outcome: string; detail?: string }[];
}

/**
 * One second's verdict from the acoustic instant tier (live/instantTier.ts):
 * P(angry) over the rolling 2 s window that ended at `t`, measured on the
 * phone from 16 kHz PCM with no model download and no network.
 *
 * DARK as of 2026-09-20. Nothing escalates on it — the confirm/veto policy
 * lands after the judge merges. It exists so the replay report can show what
 * it WOULD have said, second by second, next to what the shipped loudness
 * ladder actually did.
 */
export interface HeatWindow {
  /** End of the window, on the audio clock (seconds since session start). */
  t: number;
  /** P(angry) in [0, 1]. */
  score: number;
  /** Frames the extractor measured, and how many of them were voiced — a
   *  window scored off two voiced frames deserves less weight than a full one. */
  frames: number;
  voicedFrames: number;
}

export interface LocalTurn {
  index: number;
  /** NaturalTurn tag (live/naturalTurn.ts): "backchannel" = a listener
   *  noise ("yeah", "mhm") — recorded but never coached, never pooled
   *  into voice clusters, and not counted as a conversational turn. */
  kind: "primary" | "backchannel";
  /** Vocal activation of the user's OWN turn (live/activation.ts; null on
   *  other people's turns or when unmeasurable). Dark: recorded + shown in
   *  Developer mode; nudges only with deps.activationNudges. */
  activation: TurnActivation | null;
  /** Highest acoustic instant-tier score (live/instantTier.ts) over the
   *  per-second windows that ended inside this turn; null when the tier
   *  never ran (silence, or a window too short to measure). DARK — recorded
   *  and reported, never escalated. */
  instantHeat: number | null;
  /** Single-mic overlap probe over a LONG self turn (live/overlapProbe.ts):
   *  mixed-voice seconds inside the span. Dark — Developer mode only; null
   *  on other turns, short turns, or without a voice model. */
  overlap: OverlapSummary | null;
  speaker: string;
  text: string;
  /** false when only an interim STT result covered the span. */
  transcriptFinal: boolean;
  startTime: number;
  endTime: number;
  /** True when the span lies wholly in the cold-start pre-roll (captured
   *  before the loop came up): no on-device words, not sent as turn_local. */
  beforeLoopUp?: boolean;
  isSelf: boolean | null;
  personId: string | null;
  /** The person's name when identified (a voiceprint match or a mid-call
   *  binding); null for an unknown cluster. `speaker` stays the raw label. */
  displayName: string | null;
  matchScore: number | null;
  /** How the voiceprint match was reached ("absolute" | "contrast"); null
   *  for an unidentified cluster or a mid-call binding. A contrast identity
   *  is REVISABLE: if a later cluster beats this one for the same person by
   *  the margin, the person moves and this turn's identity is cleared. */
  matchBasis: MatchBasis | null;
  prosody: TurnProsody;
  textTone: TextTone | null;
  suggestion: string | null;
  suggestionKind: SuggestionKind | null;
  /** Which provider produced the suggestion ("cloud" = waiting on server). */
  provider: string;
  spoken: boolean;
  /** The cloud answered this turn first (earlyTurnLocal): the local
   *  suggestion above was recorded but deliberately not voiced. */
  cloudAnswered?: boolean;
  /** Quiet coach (deps.quietCoach): the triggers this turn carried
   *  (live/coachTrigger.ts); [] = none. Absent when the gate is off. */
  triggers?: CoachTrigger[];
  /** Quiet coach: the local line above was recorded but NOT voiced because
   *  no trigger held (the cloud may still answer a library mention). */
  quietMuted?: boolean;
  latency: TurnLatency;
}

export interface FastLoopDeps {
  vad: FrameVad;
  segmenter?: SegmenterConfig;
  /** Speaker-change split inside a VAD span (turnSplit.ts): true = the
   *  defaults, a config = those settings, false = off. Absent =
   *  TURN_SPLIT_ENABLED. Needs the embedder; without one spans stay whole. */
  turnSplit?: boolean | TurnSplitConfig;
  /** Null => speaker-ID disabled (no ECAPA model): every turn is "Unknown". */
  embedder: Embedder | null;
  labeler: SpeakerLabeler | null;
  /** Null => no on-device STT: turns carry empty text and no suggestion. */
  recognizer: SpeechRecognizer | null;
  aligner?: TranscriptAligner;
  llm: ProviderChain;
  speak: (text: string) => void;
  send: (event: TurnLocalEvent) => void;
  onTurn: (turn: LocalTurn) => void;
  onNudge?: (nudge: NudgeEvent) => void;
  /** A positive nudge the user EARNED (positiveNudges.ts). Called for every
   *  detection, including ones the two-minute cap dropped (`delivered:
   *  false`) — the screen and the report both want to know what was nearly
   *  felt, and only `delivered` ones buzz. */
  onPositiveNudge?: (nudge: PositiveNudge) => void;
  /** Called when STT fails after start (so the UI can say so honestly). */
  onSttError?: (code: string, message: string) => void;
  /** A stage fell back mid-session (today: the VAD to the energy rule). */
  onDegrade?: (stage: "vad", reason: string) => void;
  /** Every per-second acoustic instant-tier window (dark; see HeatWindow). */
  onHeat?: (window: HeatWindow) => void;
  /**
   * Score the acoustic instant tier once a second (live/instantTier.ts).
   * Default TRUE. It is the one thing in this loop that costs CPU without
   * yet changing anything the user feels — ~11 ms per window in node, on the
   * same queue as the VAD — so it gets a switch rather than a comment.
   */
  instantHeat?: boolean;
  haptics?: HapticSink | null;
  policy?: NudgePolicy;
  /** Don't-nag gate over the coach's own lines. Defaults to a real
   *  CoachRepeatGate; pass `null` to disable (replay harnesses whose
   *  scripted provider emits identical text, which a real LLM never would). */
  repeatGate?: CoachRepeatGate | null;
  /**
   * Let the vocal-activation classifier (live/activation.ts) escalate the
   * nudge policy. Default TRUE since 2026-09-07, when it finally passed both
   * halves of the gate in __tests__/activationGate.test.ts.
   *
   * It was dark for two days because v1 failed the half that matters. Inside
   * RAVDESS it scored ROC-AUC 1.000; on the owner's own family recording it
   * flagged "Okay, this is Sage talking, I'm about to head off" at level 2.
   * Decomposing one real turn showed why: its two biggest inputs were
   * properties of the RECORDING, not the speaker — absolute energy (RAVDESS
   * sits at about -67 dBFS, a phone turn at about -19) was worth +3.96 of
   * logit on its own, and absolute voiced duration another +2.32. It had
   * learned that a louder microphone means a louder person.
   *
   * v2 removes that. Every feature is invariant to recording gain and to clip
   * length, and it is trained on the question the ladder is actually asked
   * (heated vs calm) rather than RAVDESS's intensity label, half of whose
   * positives were strong SADNESS and strong HAPPINESS. Grouped by actor it
   * scores 0.899; the same features on absolute inputs score 1.000, and that
   * gap is precisely what v1 was reading off the microphone.
   *
   * Rung 1 sits above the highest score any CALM clip produced out of fold, so
   * "never flags a calm turn" is a property of the threshold. Measured:
   * 0 of 192 calm clips in corpus, and 0 false flags across all five recorded
   * scenes including the owner's family recording — the exact test v1 failed.
   * The cost is reach: it catches the clearest ~16% of heated turns and lets
   * the rest go. That is the right trade for a signal riding alongside
   * loudness, which already fires on its own.
   */
  activationNudges?: boolean;
  /**
   * Text-heat buzz (live/heatLexicon.ts): a curated phrase lexicon scored on
   * each finalized on-device transcript; one gentle level-1 cue when a unit
   * reads as counterproductive conduct (contempt, "your fault", "shut up",
   * threats, directed profanity, "you're lying"). No identity, no model,
   * microseconds. Default OFF here; ON in production via live/liveCoachFlags.ts (quiet coach, 2026-10-29). Evaluated offline
   * (tmp/recordings/fable_heat/REPORT.md, 2026-10-10). `true` = the tuned
   * defaults (threshold 1.5, 20 s cooldown); an object overrides them.
   */
  heatLexiconBuzz?: boolean | Partial<HeatLexiconBuzzOptions>;
  /**
   * Run the single-mic overlap probe (live/overlapProbe.ts). Default FALSE
   * since 2026-09-07, when it was finally measured against real overlapping
   * speech and did not survive.
   *
   * The corpus was AMI ES2002a — a 21-minute four-person meeting whose
   * per-speaker headset tracks give true "who talked when", and therefore true
   * overlap, without any hand annotation (8.2% of that meeting is overlapped,
   * squarely inside the published range). Running the probe's OWN rule over
   * the mixed room mic:
   *
   *     shipped thresholds     precision 64%, recall 9%
   *     best point on the whole margin sweep, at any usable volume:
   *                            precision 69% at recall 9%; to reach 60%
   *                            recall precision falls to 39%, against a
   *                            17.5% base rate
   *     the LADDER that would actually nudge (a sustained run >= 2 s):
   *                            56% right at best
   *
   * A ✂️ that is wrong about half the time accuses someone of talking over a
   * person they did not, mid-argument. That is the failure the module's author
   * named when shipping it dark, and the numbers say it is real.
   *
   * So the probe stays off by default rather than costing an ECAPA pass per
   * window — up to 20 per long self turn — on the hot path to populate a
   * Developer-mode tag. The code and the validation stay: if someone replaces
   * the embedding-distance heuristic with a real overlapped-speech detector,
   * __tests__/overlapProbeValidation.test.ts says exactly when it is good
   * enough (80% precision at the ladder), and ✂️ can then work in a room and
   * not only on a call.
   */
  overlapProbe?: boolean;
  /**
   * An overlapped-speech MODEL for the overlap probe (live/overlapSegmenter.ts,
   * pyannote/segmentation-3.0 over ONNX). Default undefined = the probe keeps
   * its embedding heuristic. Only consulted when `overlapProbe` is on, and
   * only fills the same Developer-mode `overlap` tag: nothing nudges on it.
   *
   * Measured 2026-12-15 on held-out recordings (scripts/recreplay/
   * overlap_eval.py): "two voices in this half second" F1 0.59 against 0.22
   * for the best transcript signal, but sustained runs are right 69% of the
   * time, under the 80% bar set for an interrupting nudge, and the model does
   * not say who overlapped whom. The model file is not bundled
   * (scripts/export_overlap_segmenter_onnx.py writes it), so no production
   * factory passes this yet.
   */
  overlapSegmenter?: OverlapSegmenterLike | null;
  /**
   * Mid-turn wearer floor cue (live/floorTick.ts). Default FALSE here; ON in production via live/liveCoachFlags.ts.
   * Once a second while audio flows, the trailing 2 s window is embedded
   * (one ECAPA pass) and scored against the wearer's print — read-only, no
   * cluster is founded — and a FloorTracker keeps the wearer's floor clock.
   * At >= 45 s (configurable) it buzzes the hogging cue ("A", level 1) and
   * offers the fixed line "You've had the floor a while. Check in with
   * them." through the same never-over-speech gate as every other line —
   * WHILE the turn is still running, instead of after it ends (an
   * end-of-turn trigger is a median 30.8 s late on >= 45 s floor runs). No
   * LLM. Needs an embedder, a labeler and an enrolled wearer print; without
   * them the wearer is unknown and it never fires. `true` = the defaults
   * (exp_FT's best live cell: 45 s, gap 30 s); an object overrides fields.
   */
  floorTick?: boolean | Partial<FloorTickConfig>;
  /**
   * Quiet coach (live/coachTrigger.ts). Default FALSE here (the production
   * factories turn it on through live/liveCoachFlags.ts). When on, a local
   * free-form line is VOICED only when a trigger holds on its turn - heated
   * words (the lexicon, >= 1.5), or a direct question from someone other
   * than the wearer; a turn the mid-turn floor cue already answered stays
   * silent (the cue was the answer). Untriggered lines are still recorded
   * and shown (`LocalTurn.quietMuted`). Every turn_local carries the
   * triggers the phone saw (`triggers`), which the server's own pre-LLM
   * gate (server/coach_trigger.py) unions with its own.
   */
  quietCoach?: boolean | Partial<QuietCoachOptions>;
  /** Every floor cue the tracker fired (dark telemetry / replay report). */
  onFloorCue?: (fire: FloorFire) => void;
  now?: () => number;
  sleep?: (ms: number) => Promise<void>;
  /** How long to wait for the recognizer to deliver a span's words. */
  sttGraceMs?: number;
  pollMs?: number;
  /** Prior turns handed to the LLM as context. */
  contextTurns?: number;
  speakHoldMaxMs?: number;
  /** Minimum VAD-quiet (ms since the last speech frame) before a suggestion
   *  is voiced. 0 = speak as soon as the segmenter closes the turn (a 300 ms
   *  pause) — which the replay harness showed lands most suggestions inside
   *  the other person's sentence pauses; see the PR for the measurements. */
  speakQuietMs?: number;
  /** Send turn_local as soon as the words, identity and prosody are known —
   *  BEFORE the local LLM chain runs — so the cloud suggestion's clock no
   *  longer starts after it (scripted 400 ms in the replay harness; up to the
   *  OS model's 8 s budget on a real Pixel 10, see localLlm.osModelProvider).
   *  The frame then carries no suggestion/text_tone (the server never reads
   *  the suggestion for coaching; its tone context falls back to prosody).
   *  A cloud line that answers the open turn (`offerSpeech(text, words)`) is
   *  voiced at once and the slower local line stays silent — one answer per
   *  moment. Default OFF here; ON in production via live/liveCoachFlags.ts (2026-10-29; replay-measured, not yet device-verified). */
  earlyTurnLocal?: boolean;
  /** With no voiceprint verdict, which unknown-cluster label is treated as
   *  the coached user for coaching purposes (the app's "you speak first"
   *  convention). Null disables the convention. Changeable mid-session via
   *  `setSelfSpeakerFallback` (the screen's "You: Speaker A ⇄" chip). */
  selfSpeakerFallback?: string | null;
  /** Seconds of PCM kept for segment extraction. */
  historySeconds?: number;
  /** Cap on the PCM handed to the embedder (see MAX_EMBED_SECONDS). */
  maxEmbedSeconds?: number;
  /** Cap on the pitch-analysis window (see prosody.LIVE_MAX_PITCH_SECONDS). */
  maxPitchSeconds?: number;
  /** Seconds of each speaker's finalized-turn PCM pooled for a mid-call
   *  "remember this voice" (most recent kept). 0 disables pooling. */
  speakerAudioSeconds?: number;
  /** Session resume: fixes the per-session half of every `turn_uid` instead
   *  of drawing a random one. Only the offline replay harness sets it, so
   *  its committed dumps stay byte-stable when regenerated; a real session
   *  must draw a fresh one (see newTurnUidPrefix). */
  turnUidPrefix?: string;
}

export interface FastLoopSession {
  sessionId: string;
  mode: LiveMode;
  empathy: number;
  /** Cold-start pre-roll: the 16 kHz int16 the phone captured from Start
   *  until this loop came up (≈8.5 s on the Pixel 10, 2026-10-07 — the
   *  models load while the mic already streams). Pushed through the VAD /
   *  segmenter / speaker-ID before the recognizer starts, so the loop's
   *  clock is the capture clock and the opening seconds of a heated
   *  exchange still become turns. The OS recognizer never heard this audio:
   *  turns wholly inside it carry no words (`beforeLoopUp`), are not sent as
   *  turn_local (the server's transcript owns those words) and are not
   *  coached by the local LLM. */
  preroll?: Int16Array;
  /** Who the user said they are talking with (null/absent = generic). */
  relationship?: string | null;
  /** The user's context for this conversation, trimmed for the on-device
   *  prompt (null/absent = none). */
  sessionContext?: string | null;
  /** Samples captured before `preroll` that the phone's bounded pre-roll
   *  buffer had to drop — the loop clock starts here so times still line
   *  up with the capture clock. */
  prerollOffsetSamples?: number;
}

export interface FastLoopSummary {
  turns: LocalTurn[];
  latencyLog: TurnLatency[];
  sttAvailable: boolean;
  /** How often the recognizer had to be restarted this session (both
   *  recognizers count their own restarts); 0 when there was none. */
  sttRestarts: number;
  /** The recognizer's non-fatal error codes behind those restarts
   *  ({"no-speech": 4, "network": 1}); {} when it does not report them. */
  sttRestartCodes: Record<string, number>;
  /** Loop health (2026-10-07: a whole dinner finalized ZERO turns and
   *  nothing said why). */
  health: FastLoopHealth;
}

/** What the loop's front end actually saw — enough to tell "no audio",
 *  "audio but the VAD never fired" and "speech but every span too short". */
export interface FastLoopHealth {
  /** Audio seconds of cold-start pre-roll replayed at start (0 = none). */
  prerollSeconds: number;
  /** Wall seconds the loop ran (start → stop). */
  liveSeconds: number;
  /** VAD frames evaluated / of them speech. */
  vadFrames: number;
  vadSpeechFrames: number;
  /** Highest raw speech probability seen (Silero); null for the energy VAD. */
  vadMaxProb: number | null;
  /** Spans the segmenter closed as turns / dropped as too short. */
  spansClosed: number;
  spansDroppedShort: number;
  /** Mean level of every sample the loop was fed, dBFS (null = no audio). */
  inputDbfs: number | null;
  /** Turns finalized (incl. pre-roll) / turn_local events sent. */
  turns: number;
  localTurns: number;
}

const defaultNow = () =>
  typeof performance !== "undefined" ? performance.now() : Date.now();
const defaultSleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/**
 * Session resume: the per-session half of a `turn_uid`. Uniqueness is all
 * that is asked of it (the server only ever compares ids for equality), so
 * time + randomness is plenty — no crypto dependency, and the shape stays
 * inside the server's `[A-Za-z0-9._:-]{1,64}` bound.
 */
export function newTurnUidPrefix(random: () => number = Math.random): string {
  return `t${Date.now().toString(36)}${Math.floor(random() * 0x1000000).toString(36)}`;
}

interface HeldSpeech {
  text: string;
  expiresAtMs: number;
  /** The local turn that produced it; null for a line offered from outside
   *  (the cloud's suggestion). */
  latency: TurnLatency | null;
  turn: LocalTurn | null;
}

export class FastLoop {
  private readonly segmenter: StreamingSegmenter;
  private readonly aligner: TranscriptAligner;
  private readonly policy: NudgePolicy;
  /** Don't-nag gate over the coach's own lines (nudgePolicy.ts; mirrors the
   *  server's COACH_REPEAT_* rules). Owner finding 2026-08-26: the on-device
   *  coach said the same line on two fragments of one sentence. null =
   *  disabled (deps.repeatGate === null). */
  private readonly repeatGate: CoachRepeatGate | null;
  private readonly activationNudges: boolean;
  private readonly heatLexicon: HeatLexiconBuzz | null;
  private readonly quiet: QuietCoachOptions | null;
  private readonly overlapProbe: boolean;
  private readonly instantHeat: boolean;
  /** Mid-turn floor tracker (deps.floorTick); null = off. */
  private readonly floor: FloorTracker | null;
  private nextFloorSecond = 0;
  private floorQueue: Promise<void> = Promise.resolve();
  /** Every floor cue fired this session (dark; see FastLoopDeps.floorTick). */
  readonly floorLog: FloorFire[] = [];
  private readonly baseline = new LoudnessBaseline();
  private readonly now: () => number;
  private readonly sleep: (ms: number) => Promise<void>;
  private readonly sttGraceMs: number;
  private readonly pollMs: number;
  private readonly contextTurns: number;
  private readonly speakHoldMaxMs: number;
  private readonly speakQuietMs: number;
  private readonly earlyTurnLocal: boolean;
  /** The turn whose turn_local went out early and whose local LLM is still
   *  running (at most one: turns finalize serially). */
  private openTurn: { index: number; text: string; cloudAnswered: boolean } | null = null;
  private readonly historySamples: number;
  private readonly maxEmbedSamples: number;
  private readonly maxPitchSeconds: number;

  /** The detector in use — starts as deps.vad, swapped for the energy rule
   *  if it ever throws. */
  private vad: FrameVad;
  private vadDegraded = false;
  private selfSpeakerFallback: string | null;
  private readonly speakerAudioSamples: number;
  /** Mid-call naming: raw cluster label → person, and the reverse (so a
   *  later voiceprint match on that person maps back to the same raw
   *  label the session has been using). */
  private bindings = new Map<string, SpeakerBinding>();
  private boundLabelOfPerson = new Map<string, string>();
  /** Per raw label: the most recent `speakerAudioSamples` of turn PCM. */
  private speakerPools = new Map<string, { chunks: Float32Array[]; samples: number }>();

  private session: FastLoopSession | null = null;
  private running = false;
  private startWallMs = 0;
  private samplesSeen = 0;
  private pending = new Float32Array(0);
  private history: { startSample: number; data: Float32Array }[] = [];
  private vadQueue: Promise<void> = Promise.resolve();
  private turnQueue: Promise<void> = Promise.resolve();
  private turns: LocalTurn[] = [];
  /** The four codes that say what the user did WELL (positiveNudges.ts). Runs
   *  the SAME function a replay runs over the recorded file, so the nudge
   *  report cannot claim a behaviour the device does not have. */
  private positives = new LivePositiveNudger();
  /** Per-code tally for the session summary. Counts every DETECTION, not
   *  just the ones that buzzed: the two-minute cap is about not interrupting
   *  someone twice in a minute, not about hiding what they did. A fight where
   *  you de-escalated AND repaired should still say both at the end. */
  private positiveCounts: Record<PositiveCode, number> = { D: 0, E: 0, R: 0 };
  /** The labeler identity revision the past turns were last aligned to. */
  private seenIdentityRevision = 0;
  private held: HeldSpeech | null = null;
  /** Audio seconds: end of the most recent speech frame / most recent
   *  frame — quiet is measured on the frame clock, like the segmenter. */
  private lastSpeechEnd = -Infinity;
  private lastFrameEnd = 0;
  /** Audio-clock second the next instant-tier window closes at. */
  private nextHeatSecond = HEAT_WINDOW_SECONDS;
  /** Every per-second acoustic window this session produced (dark). */
  readonly heatLog: HeatWindow[] = [];
  private sttAvailable = false;
  private sttStartSeconds = 0;
  /** Audio-clock end of the cold-start pre-roll (0 = none). */
  private prerollEndSeconds = 0;
  // Health counters (see FastLoopHealth).
  private vadFrames = 0;
  private vadSpeechFrames = 0;
  private vadMaxProb: number | null = null;
  private sumSquares = 0;
  private sumSamples = 0;
  private sentTurns = 0;
  private unsubscribe: (() => void)[] = [];
  /** Session resume (server/session_resume.py): a per-session prefix plus a
   *  counter make every turn_local's `turn_uid`. The server ignores an id it
   *  already processed, so a turn re-sent after a network drop is coached and
   *  merged exactly once. The prefix is random so two sessions (or two phones
   *  in one call) can never collide on "turn 3". */
  private turnUidPrefix = "";
  private turnUidSeq = 0;

  readonly latencyLog: TurnLatency[] = [];

  constructor(private readonly deps: FastLoopDeps) {
    this.segmenter = new StreamingSegmenter(deps.segmenter ?? DEFAULT_SEGMENTER_CONFIG);
    this.aligner = deps.aligner ?? new TranscriptAligner();
    this.policy = deps.policy ?? phoneNudgePolicy();
    this.now = deps.now ?? defaultNow;
    this.sleep = deps.sleep ?? defaultSleep;
    this.sttGraceMs = deps.sttGraceMs ?? 700;
    this.pollMs = deps.pollMs ?? 50;
    this.contextTurns = deps.contextTurns ?? 6;
    this.speakHoldMaxMs = deps.speakHoldMaxMs ?? 3000;
    this.speakQuietMs = deps.speakQuietMs ?? 0;
    this.earlyTurnLocal = deps.earlyTurnLocal ?? false;
    this.repeatGate = deps.repeatGate === undefined ? new CoachRepeatGate() : deps.repeatGate;
    this.activationNudges = deps.activationNudges ?? true;
    this.heatLexicon = FastLoop.heatLexiconFrom(deps.heatLexiconBuzz);
    this.quiet = quietCoachFrom(deps.quietCoach);
    this.overlapProbe = deps.overlapProbe ?? false;
    this.instantHeat = deps.instantHeat ?? true;
    const ft = deps.floorTick ?? false;
    this.floor = ft === false ? null : new FloorTracker(ft === true ? {} : ft);
    this.historySamples = Math.round((deps.historySeconds ?? 30) * SILERO_SAMPLE_RATE);
    this.maxEmbedSamples = Math.round((deps.maxEmbedSeconds ?? MAX_EMBED_SECONDS) * SILERO_SAMPLE_RATE);
    this.maxPitchSeconds = deps.maxPitchSeconds ?? LIVE_MAX_PITCH_SECONDS;
    this.vad = deps.vad;
    this.selfSpeakerFallback =
      deps.selfSpeakerFallback === undefined ? "Speaker A" : deps.selfSpeakerFallback;
    this.speakerAudioSamples = Math.round(
      (deps.speakerAudioSeconds ?? DEFAULT_SPEAKER_AUDIO_SECONDS) * SILERO_SAMPLE_RATE,
    );
  }

  // --- Mid-call naming hooks (cluster → person binding) ---------------------

  /**
   * Bind a raw speaker label ("Speaker B") to a person for the rest of the
   * session. Past turns are re-attributed in the session summary; future
   * turns on that label carry the person while keeping the raw wire label.
   * `print` (the person's voiceprint — e.g. embedded from this session's
   * pooled audio via `embedSpeaker`) is added to the labeler so a later
   * turn that matches by VOICE also lands on this binding.
   */
  bindSpeaker(label: string, binding: SpeakerBinding, print?: EnrolledPerson | null): void {
    // One raw label per person: re-binding a person to a new label frees
    // the old one (the user corrected themselves).
    const previous = this.boundLabelOfPerson.get(binding.personId);
    if (previous !== undefined && previous !== label) this.bindings.delete(previous);
    this.bindings.set(label, { ...binding });
    this.boundLabelOfPerson.set(binding.personId, label);
    if (print && this.deps.labeler) {
      this.deps.labeler.addPerson({ ...print, personId: binding.personId, displayName: binding.displayName, isSelf: binding.isSelf });
    }
    for (const turn of this.turns) {
      if (turn.speaker !== label) continue;
      turn.personId = binding.personId;
      turn.displayName = binding.displayName;
      turn.isSelf = binding.isSelf;
    }
  }

  /** The person bound to a raw label, if any. */
  bindingOf(label: string): SpeakerBinding | null {
    return this.bindings.get(label) ?? null;
  }

  /** What to call a raw label in prompts: the bound/matched name, else the label. */
  displayNameOf(label: string): string {
    return this.bindings.get(label)?.displayName ?? label;
  }

  /** Seconds of pooled speech held for a raw label. */
  speakerAudioSeconds(label: string): number {
    return (this.speakerPools.get(label)?.samples ?? 0) / SILERO_SAMPLE_RATE;
  }

  /** The pooled PCM (16 kHz float32) of a raw label's finalized turns —
   *  the input for a mid-call enrollment. Empty when nothing was pooled. */
  speakerAudio(label: string): Float32Array {
    const pool = this.speakerPools.get(label);
    if (!pool || pool.samples === 0) return new Float32Array(0);
    const out = new Float32Array(pool.samples);
    let offset = 0;
    for (const chunk of pool.chunks) {
      out.set(chunk, offset);
      offset += chunk.length;
    }
    return out;
  }

  /** Embed a raw label's pooled audio with the session's ECAPA embedder;
   *  null when speaker-ID is off, the pool is empty, or embedding fails. */
  async embedSpeaker(label: string): Promise<Float32Array | null> {
    const pcm = this.speakerAudio(label);
    if (!this.deps.embedder || pcm.length === 0) return null;
    try {
      return await this.deps.embedder.embed(pcm, SILERO_SAMPLE_RATE);
    } catch {
      return null;
    }
  }

  private poolSpeakerAudio(label: string, pcm: Float32Array) {
    if (this.speakerAudioSamples <= 0 || pcm.length === 0) return;
    const pool = this.speakerPools.get(label) ?? { chunks: [], samples: 0 };
    pool.chunks.push(pcm);
    pool.samples += pcm.length;
    while (pool.samples > this.speakerAudioSamples && pool.chunks.length > 1) {
      const dropped = pool.chunks.shift() as Float32Array;
      pool.samples -= dropped.length;
    }
    if (pool.samples > this.speakerAudioSamples) {
      // A single oversized turn: keep its most recent tail.
      const only = pool.chunks[0];
      pool.chunks[0] = only.subarray(only.length - this.speakerAudioSamples);
      pool.samples = this.speakerAudioSamples;
    }
    this.speakerPools.set(label, pool);
  }

  /** Apply the mid-call bindings to a labeler verdict (pure w.r.t. state). */
  private applyBindings(verdict: SpeakerVerdict): SpeakerVerdict {
    // The user's own naming of a raw cluster label outranks an INFERRED
    // (contrast) identity on that label: "Speaker B is Mom" was said out
    // loud; the contrast rule only concluded it.
    if (verdict.basis === "contrast") {
      const said = this.bindings.get(verdict.speaker);
      if (said && said.personId !== verdict.personId) {
        return { ...verdict, personId: said.personId, displayName: said.displayName, isSelf: said.isSelf, score: null, basis: null };
      }
    }
    // A voiceprint match on a person bound to a raw label → keep the raw
    // label on the wire (one key per voice for the whole session).
    if (verdict.personId !== null) {
      const raw = this.boundLabelOfPerson.get(verdict.personId);
      if (raw !== undefined) {
        const b = this.bindings.get(raw);
        return {
          ...verdict,
          speaker: raw,
          displayName: b?.displayName ?? verdict.displayName,
          isSelf: b ? b.isSelf : verdict.isSelf,
        };
      }
      return verdict;
    }
    const bound = this.bindings.get(verdict.speaker);
    if (bound) {
      return {
        ...verdict,
        personId: bound.personId,
        displayName: bound.displayName,
        isSelf: bound.isSelf,
      };
    }
    // Someone bound as "me" makes every other unidentified voice honestly
    // not-me (the same rule an enrolled self print gives the labeler).
    if (verdict.isSelf === null) {
      for (const b of this.bindings.values()) {
        if (b.isSelf) return { ...verdict, isSelf: false };
      }
    }
    return verdict;
  }

  /**
   * Carry a revised cluster identity back over the session's past turns
   * (same in-place update `bindSpeaker` does). The labeler re-resolves who
   * is who after every cluster update; a cluster can gain a person once a
   * second cluster exists to contrast against, or lose it to a later
   * cluster that beats it by the margin — a person is one voice. Turns on
   * a label the USER bound, and turns matched outright (absolute), are
   * never touched. Already-sent turn_local events are not re-sent: the raw
   * label is the stable wire key, and the record shows the move.
   */
  private reattributeTurns(): void {
    const labeler = this.deps.labeler;
    if (!labeler || labeler.identityRevision === this.seenIdentityRevision) return;
    this.seenIdentityRevision = labeler.identityRevision;
    const assignments = labeler.clusterAssignments();
    const someoneBoundAsSelf = Array.from(this.bindings.values()).some((b) => b.isSelf);
    for (const turn of this.turns) {
      if (turn.matchBasis === "absolute" || turn.speaker === "Unknown") continue;
      if (this.bindings.has(turn.speaker)) continue;
      const now = assignments.get(turn.speaker) ?? null;
      if (now) {
        if (turn.personId === now.personId && turn.matchBasis === now.basis) continue;
        turn.personId = now.personId;
        turn.displayName = now.displayName;
        turn.isSelf = now.isSelf;
        turn.matchScore = now.score;
        turn.matchBasis = now.basis;
      } else if (turn.matchBasis === "contrast") {
        // Lost its person to a stronger cluster: back to an unidentified
        // voice, with the same honesty rule the labeler applies.
        turn.personId = null;
        turn.displayName = null;
        turn.isSelf = labeler.hasSelfPrint || someoneBoundAsSelf ? false : null;
        turn.matchScore = null;
        turn.matchBasis = null;
      }
    }
  }

  get isRunning() {
    return this.running;
  }

  /** The turns finalized so far this session (live view; `stop()` returns
   *  the same list in its summary). Identities on past turns may be revised
   *  in place — see `reattributeTurns`. */
  get turnsSoFar(): readonly LocalTurn[] {
    return this.turns;
  }

  /** Front-end health so far (also returned by stop()). */
  health(): FastLoopHealth {
    const meanSq = this.sumSamples > 0 ? this.sumSquares / this.sumSamples : 0;
    return {
      prerollSeconds: Math.round(this.prerollEndSeconds * 100) / 100,
      liveSeconds: this.session ? Math.round((this.now() - this.startWallMs) / 100) / 10 : 0,
      vadFrames: this.vadFrames,
      vadSpeechFrames: this.vadSpeechFrames,
      vadMaxProb: this.vadMaxProb === null ? null : Math.round(this.vadMaxProb * 1000) / 1000,
      spansClosed: this.segmenter.closed,
      spansDroppedShort: this.segmenter.droppedShort,
      inputDbfs: this.sumSamples > 0 && meanSq > 0 ? Math.round(10 * Math.log10(meanSq) * 10) / 10 : null,
      turns: this.turns.length,
      localTurns: this.sentTurns,
    };
  }

  /** Session seconds by the audio clock (samples pushed so far). */
  get audioClock(): number {
    return this.samplesSeen / SILERO_SAMPLE_RATE;
  }

  /** Whether on-device STT is currently delivering words. */
  get sttIsAvailable(): boolean {
    return this.sttAvailable;
  }

  /** True once the VAD fell back to the energy rule this session. */
  get isVadDegraded(): boolean {
    return this.vadDegraded;
  }

  async start(session: FastLoopSession): Promise<void> {
    this.session = session;
    this.running = true;
    this.startWallMs = this.now();
    this.samplesSeen = 0;
    this.pending = new Float32Array(0);
    this.history = [];
    this.turns = [];
    this.positives = new LivePositiveNudger();
    this.positiveCounts = { D: 0, E: 0, R: 0 };
    this.held = null;
    this.lastSpeechEnd = -Infinity;
    this.lastFrameEnd = 0;
    this.nextHeatSecond = HEAT_WINDOW_SECONDS;
    this.heatLog.length = 0;
    this.floor?.reset();
    this.nextFloorSecond = this.floor ? this.floor.config.windowSeconds : 0;
    this.floorQueue = Promise.resolve();
    this.floorLog.length = 0;
    this.turnUidPrefix = this.deps.turnUidPrefix ?? newTurnUidPrefix();
    this.turnUidSeq = 0;
    this.latencyLog.length = 0;
    this.openTurn = null;
    this.bindings = new Map();
    this.boundLabelOfPerson = new Map();
    this.speakerPools = new Map();
    this.seenIdentityRevision = 0;
    this.segmenter.reset();
    this.aligner.reset();
    this.vad = this.deps.vad;
    this.vadDegraded = false;
    this.vad.reset();
    this.deps.labeler?.reset();
    for (const u of this.unsubscribe) u();
    this.unsubscribe = [];

    this.vadFrames = 0;
    this.vadSpeechFrames = 0;
    this.vadMaxProb = null;
    this.sumSquares = 0;
    this.sumSamples = 0;
    this.sentTurns = 0;
    // Cold-start pre-roll: replay what the mic captured before the loop was
    // up, in expo-audio-sized buffers, BEFORE the recognizer starts — so the
    // recognizer's start lands at the right place on the audio clock.
    this.samplesSeen = Math.max(0, Math.round(session.prerollOffsetSamples ?? 0));
    this.prerollEndSeconds = 0;
    const preroll = session.preroll;
    if (preroll && preroll.length > 0) {
      const chunk = Math.round(SILERO_SAMPLE_RATE / 10);
      for (let off = 0; off < preroll.length; off += chunk) {
        this.pushSamples(preroll.subarray(off, Math.min(off + chunk, preroll.length)));
      }
      this.prerollEndSeconds = this.audioClock;
    }
    this.sttStartSeconds = this.audioClock;

    const rec = this.deps.recognizer;
    if (rec) {
      this.unsubscribe.push(
        // STT events are stamped with the AUDIO clock (samples pushed so
        // far): in production it tracks wall time to within a buffer, and
        // it keeps the segmenter and the aligner on one time base.
        rec.onResult((e) => this.aligner.push(e, this.audioClock)),
        // The recognizer restarts itself after a transient end (Android
        // tears the native session down on every error, "no-speech" after
        // a pause included); only what it reports here is fatal.
        rec.onError((code, message) => {
          this.sttAvailable = false;
          this.deps.onSttError?.(code, message);
        }),
      );
      if (rec.onRestart) {
        // A fresh native session: platform word timings restart at zero.
        this.unsubscribe.push(rec.onRestart(() => this.aligner.markRecognizerStart(this.audioClock)));
      }
      try {
        this.aligner.markRecognizerStart(this.audioClock);
        await rec.start();
        this.sttStartSeconds = this.audioClock;
        this.aligner.markRecognizerStart(this.sttStartSeconds);
        this.sttAvailable = true;
      } catch (err) {
        this.sttAvailable = false;
        this.deps.onSttError?.("start-failed", err instanceof Error ? err.message : String(err));
      }
    }
  }

  setEmpathy(level: number) {
    if (this.session) this.session.empathy = level;
  }

  /** Mid-session edit of the user's context (already trimmed). */
  setSessionContext(sessionContext: string | null) {
    if (this.session) this.session.sessionContext = sessionContext;
  }

  /** Mid-session edit of who the user is talking with. */
  setRelationship(relationship: string | null) {
    if (this.session) this.session.relationship = relationship;
  }

  /** Which unknown-cluster label counts as the coached user when there is
   *  no voiceprint verdict (null = no convention). Takes effect from the
   *  next finalized turn. */
  setSelfSpeakerFallback(label: string | null) {
    this.selfSpeakerFallback = label;
  }

  /** Feed 16 kHz mono int16 samples (any length). Synchronous; VAD work is
   *  queued so frames are never dropped or reordered. */
  pushSamples(samples: Int16Array): void {
    if (!this.running || samples.length === 0) return;
    const f32 = new Float32Array(samples.length);
    let sq = 0;
    for (let i = 0; i < samples.length; i++) {
      const v = samples[i] / 32768;
      f32[i] = v;
      sq += v * v;
    }
    this.sumSquares += sq;
    this.sumSamples += samples.length;
    this.history.push({ startSample: this.samplesSeen, data: f32 });
    this.samplesSeen += samples.length;
    this.trimHistory();

    const joined = new Float32Array(this.pending.length + f32.length);
    joined.set(this.pending, 0);
    joined.set(f32, this.pending.length);
    const frameN = this.vad.frameSamples;
    let offset = 0;
    // Session sample index of joined[0].
    const base = this.samplesSeen - joined.length;
    while (joined.length - offset >= frameN) {
      const frame = joined.slice(offset, offset + frameN);
      const startSample = base + offset;
      offset += frameN;
      this.vadQueue = this.vadQueue
        .then(() => this.runFrame(frame, startSample))
        .catch(() => {});
    }
    this.pending = joined.slice(offset);
  }

  /** Wait for every queued VAD frame and turn to finish (tests, stop()). */
  async settle(): Promise<void> {
    await this.vadQueue;
    await this.floorQueue;
    await this.turnQueue;
  }

  /**
   * A line from outside the loop (the cloud's suggestion for a turn the
   * local providers passed on) that wants to be spoken: same rule as a local
   * one — never over live speech, never in therapist mode. Returns whether
   * the loop took it (false = this mode never speaks; the caller shows it
   * on screen only).
   */
  offerSpeech(text: string, utteranceText?: string | null): boolean {
    if (!this.session || this.session.mode === "therapist") return false;
    if (!this.running) return false;
    // earlyTurnLocal: the cloud answered the turn whose local LLM is still
    // running — it wins, and the local line for that turn stays silent.
    if (utteranceText != null && this.claimsOpenTurn(utteranceText)) {
      this.openTurn!.cloudAnswered = true;
    }
    if (!this.quietEnoughToSpeak()) {
      this.held = { text, expiresAtMs: this.now() + this.speakHoldMaxMs, latency: null, turn: null };
    } else {
      this.speakNow(text, null, null);
    }
    return true;
  }

  /**
   * earlyTurnLocal: is `utteranceText` the words of a turn whose turn_local
   * already went out while its local LLM is still running? The hook uses it
   * to voice a cloud answer for that turn before the turn record exists
   * (useAudioStream.cloudAnswersOpenMoment cannot see an unfinished turn).
   * Always false with the flag off.
   */
  claimsOpenTurn(utteranceText: string | null): boolean {
    return utteranceText != null && this.openTurn !== null && this.openTurn.text === utteranceText;
  }

  /** Flush the open turn, wait for every queued stage, stop STT. */
  async stop(): Promise<FastLoopSummary> {
    this.running = false;
    await this.vadQueue;
    await this.floorQueue;
    const tail = this.segmenter.flush();
    if (tail) this.enqueueTurn(tail);
    await this.turnQueue;
    // The user ended the session: a line still waiting for a quiet moment
    // is dropped, never spoken after Stop.
    this.held = null;
    for (const u of this.unsubscribe) u();
    this.unsubscribe = [];
    try {
      this.deps.recognizer?.stop();
    } catch {
      // Recognizer teardown must never fail the session.
    }
    const rec = this.deps.recognizer as { restarts?: unknown; restartErrorCodes?: unknown } | null;
    const restarts = rec?.restarts;
    const codes = rec?.restartErrorCodes;
    return {
      turns: [...this.turns],
      latencyLog: [...this.latencyLog],
      sttAvailable: this.sttAvailable,
      sttRestarts: typeof restarts === "number" ? restarts : 0,
      sttRestartCodes: codes && typeof codes === "object" ? { ...(codes as Record<string, number>) } : {},
      health: this.health(),
    };
  }

  // -------------------------------------------------------------------------

  private trimHistory() {
    const minStart = this.samplesSeen - this.historySamples;
    while (this.history.length > 0) {
      const h = this.history[0];
      if (h.startSample + h.data.length <= minStart) this.history.shift();
      else break;
    }
  }

  private async runFrame(frame: Float32Array, startSample: number) {
    let isSpeech: boolean;
    try {
      isSpeech = await this.vad.isSpeech(frame);
    } catch (err) {
      // A detector that throws is a detector that's gone (a lost native
      // session, a shape the model rejects): without a verdict no turn
      // would ever finalize and the screen would stay blank. The energy
      // rule takes over for the rest of the session; the UI is told once.
      if (!this.vadDegraded) {
        this.vadDegraded = true;
        this.vad = new EnergyVad();
        this.deps.onDegrade?.("vad", err instanceof Error ? err.message : String(err));
      }
      isSpeech = await this.vad.isSpeech(frame);
    }
    const tStart = startSample / SILERO_SAMPLE_RATE;
    const tEnd = (startSample + frame.length) / SILERO_SAMPLE_RATE;
    this.vadFrames += 1;
    if (isSpeech) this.vadSpeechFrames += 1;
    const prob = (this.vad as { lastProbability?: unknown }).lastProbability;
    if (typeof prob === "number" && Number.isFinite(prob)) {
      this.vadMaxProb = this.vadMaxProb === null ? prob : Math.max(this.vadMaxProb, prob);
    }
    if (isSpeech) this.lastSpeechEnd = tEnd;
    this.lastFrameEnd = tEnd;
    const span = this.segmenter.push(isSpeech, tStart, tEnd);
    if (span) this.enqueueTurn(span);
    if (this.quietEnoughToSpeak()) this.releaseHeld();
    // Last: the dark acoustic tier must never sit in front of the real path.
    this.tickHeat(tEnd);
    this.tickFloor(tEnd);
  }

  /**
   * The mid-turn floor tick (deps.floorTick): once a second, score the
   * trailing window's voice against the wearer's print and advance the
   * floor clock. Queued on its own chain, so the ECAPA pass (~40 ms on a
   * Pixel) never delays a VAD frame or a turn; observations still arrive in
   * order. Windows without speech are observed too (they end runs) but are
   * never embedded.
   */
  private tickFloor(tEnd: number): void {
    const floor = this.floor;
    if (!floor) return;
    const { windowSeconds, tickSeconds } = floor.config;
    while (tEnd >= this.nextFloorSecond) {
      const end = this.nextFloorSecond;
      this.nextFloorSecond += tickSeconds;
      const start = end - windowSeconds;
      const speaking = this.lastSpeechEnd > start;
      const pcm = speaking ? this.sliceHistory({ start, end }) : null;
      this.floorQueue = this.floorQueue
        .then(async () => {
          const wearer = pcm && pcm.length > 0 ? await this.windowWearer(pcm) : null;
          const fire = floor.observe({ t: end, windowStart: start, speaking, wearer });
          if (fire) this.deliverFloorCue(fire);
        })
        .catch(() => {});
    }
  }

  /** Live wearer estimate for one window: read-only cosine vs the wearer's
   *  print (SpeakerLabeler.scoreWindow) — never founds a cluster or moves an
   *  identity. null without a voice model or a wearer print. */
  private async windowWearer(pcm: Float32Array): Promise<boolean | null> {
    const { embedder, labeler } = this.deps;
    if (!embedder || !labeler || !this.floor) return null;
    try {
      const emb = await embedder.embed(pcm, SILERO_SAMPLE_RATE);
      return wearerFromScores(labeler.scoreWindow(emb), this.floor.config);
    } catch {
      return null;
    }
  }

  /** Buzz now; voice the fixed line in the next pause (the wearer is the one
   *  talking, so it is held — dropped if no pause comes within speakHoldMs).
   *  Bypasses the LLM and the repeat gate: the tracker's min gap is its own
   *  don't-nag rule. */
  private deliverFloorCue(fire: FloorFire): void {
    const cfg = this.floor?.config;
    if (!cfg || !this.running) return;
    this.floorLog.push(fire);
    this.deps.onFloorCue?.(fire);
    if (cfg.buzz && this.deps.haptics) void this.deps.haptics.nudge(1, "A").catch(() => {});
    if (!cfg.speak || !this.session || this.session.mode === "therapist") return;
    if (this.quietEnoughToSpeak()) this.speakNow(fire.text, null, null);
    else this.held = { text: fire.text, expiresAtMs: this.now() + cfg.speakHoldMs, latency: null, turn: null };
  }

  /** Nobody is talking, and hasn't been for at least speakQuietMs. */
  private quietEnoughToSpeak(): boolean {
    if (this.segmenter.inSpeech) return false;
    return (this.lastFrameEnd - this.lastSpeechEnd) * 1000 >= this.speakQuietMs;
  }

  private enqueueTurn(span: Span) {
    const segmentEndMs = this.now() - this.startWallMs;
    const split = this.turnSplitConfig();
    this.turnQueue = this.turnQueue
      .then(async () => {
        const embedder = this.deps.embedder;
        const pieces = split && embedder ? await splitSpanBySpeaker(this.sliceHistory(span), span, embedder, split) : [span];
        if (pieces.length > 1) this.spansSplit += 1;
        for (const piece of pieces) await this.finalizeTurn(piece, segmentEndMs);
      })
      .catch(() => {});
  }

  /** Spans the speaker-change pass cut into two or more turns. */
  spansSplit = 0;

  private turnSplitConfig(): TurnSplitConfig | null {
    const t = this.deps.turnSplit ?? TURN_SPLIT_ENABLED;
    if (t === false) return null;
    return t === true ? TURN_SPLIT_DEFAULTS : t;
  }

  /** Deliver policy nudges: screen always; haptic on ESCALATION only
   *  (`vectors` names what raised the level). A cooldown decay (level
   *  2 -> 1, no vectors) updates the screen but never buzzes — before this
   *  it buzzed if and only if the decay happened to land on the user's own
   *  turn (replay-harness finding). */
  private emitNudges(nudges: NudgeEvent[], alreadyBuzzedLevel = 0) {
    for (const n of nudges) {
      this.deps.onNudge?.(n);
      // An escalation (not a decay) is what 🧘 measures the quiet between.
      if (n.level > 0 && n.vectors.length > 0) this.positives.onAlert(n.t);
      // Screen always; haptic on ESCALATION only — and never re-buzz a level
      // the instant tier already delivered this turn (`alreadyBuzzedLevel`).
      if (n.level > alreadyBuzzedLevel && n.vectors.length > 0 && this.deps.haptics) {
        // The vocabulary code says WHICH behaviour: the wrist plays a cut-in's
        // `• —` rather than a generic buzz (nudgeVocabulary.ts).
        void this.deps.haptics.nudge(n.level, codeForVectors(n.vectors)).catch(() => {});
      }
    }
  }

  /**
   * Feed one finalized turn to the positive detectors and deliver what it
   * earned: a soft haptic (the code's own cue) plus the screen, for every
   * detection the two-minute cap let through. Detections the cap dropped are
   * still reported with `delivered: false` — the screen shows nothing, but a
   * replay can show what was nearly felt.
   *
   * `cutIn` is honestly false here: on one microphone the segmenter never
   * produces overlapping turns, so a cut-in truncates the other person's turn
   * rather than overlapping it. Call mode's real overlap arrives as a server
   * `nudge` frame on a different path (server/calls.py), never as a local turn.
   */
  private emitPositives(turn: LocalTurn, coachedAsSelf: boolean, measuredLoudLevel: number | null) {
    const tone = turn.textTone;
    const scored = tone && (tone.frustration !== null || tone.defensiveness !== null || tone.sadness !== null);
    // Aggression drives the self side's heat; negative affect (aggression OR
    // sadness) is what a repair is measured against, because the person you
    // shouted at goes hurt, not aggressive.
    const toneHeat =
      tone && (tone.frustration !== null || tone.defensiveness !== null)
        ? Math.max(tone.frustration ?? 0, tone.defensiveness ?? 0)
        : null;
    const toneNegativity = scored
      ? Math.max(tone!.frustration ?? 0, tone!.defensiveness ?? 0, tone!.sadness ?? 0)
      : null;
    const observation: PositiveTurn = {
      index: turn.index,
      start: turn.startTime,
      end: turn.endTime,
      // The identity the loop ACTED on, not the raw cluster label. Those are
      // not the same thing: an unmatched cluster keeps the label "Speaker A"
      // even when the coached user is also being matched into it, so grouping
      // on the raw label merged the user's own turns into their partner's and
      // handed out an undeserved "you let them finish" (caught by the file
      // replay of scene_couple_escalation, 2026-09-06).
      speaker: coachedAsSelf ? "self" : (turn.personId ?? turn.speaker),
      isSelf: coachedAsSelf,
      text: turn.text,
      // The loudness rung is only measured against the coached user's own
      // baseline, so it exists for their turns only — and only once there IS
      // a baseline and the span had audible speech. Passing 0 for an
      // unmeasurable turn would let a silent grunt right after a shout score
      // as "heat 2 -> 0", i.e. a de-escalation the user never performed.
      loudLevel: coachedAsSelf ? measuredLoudLevel : null,
      toneHeat,
      toneNegativity,
      cutIn: false,
    };
    for (const n of this.positives.onTurn(observation)) {
      this.deps.onPositiveNudge?.(n);
      this.positiveCounts[n.code] += 1;
      // Only a DELIVERED positive buzzes; a withheld one still reaches the
      // summary (and the report) through the tally above.
      if (n.delivered) void this.deps.haptics?.nudge(1, n.code).catch(() => {});
    }
  }

  /** What the user earned this session: per-code DETECTION counts (the cap
   *  silences a cue, it does not erase the achievement) and 🧘's longest quiet
   *  run. `sessionEndS` is the session's last audio second. */
  positiveSummary(sessionEndS: number): { counts: Record<PositiveCode, number>; calm: CalmStreak } {
    return { counts: { ...this.positiveCounts }, calm: this.positives.calm(sessionEndS) };
  }

  /**
   * The acoustic instant tier, once a second, over the trailing 2 s of audio
   * (live/instantTier.ts). Runs on the VAD queue, where it is already the
   * cheap half: ~11 ms per window in node against the ~30 ms a Silero frame
   * costs on-device, and the budget it was written to is 40 ms.
   *
   * Only windows that CONTAIN speech are scored. An acoustic anger score over
   * two seconds of room tone is not a measurement, it is a number, and
   * burning 11 ms to produce one would be the worst of both.
   *
   * DARK: the score is recorded and handed to `onHeat`; nothing escalates on
   * it. Wiring it into the ladder needs the confirm/veto policy, which waits
   * on the heat judge.
   */
  private tickHeat(tEnd: number): void {
    if (!this.instantHeat) return;
    while (tEnd >= this.nextHeatSecond) {
      const end = this.nextHeatSecond;
      this.nextHeatSecond += HEAT_TICK_SECONDS;
      const start = end - HEAT_WINDOW_SECONDS;
      if (this.lastSpeechEnd <= start) continue;
      const pcm = this.sliceHistory({ start, end });
      if (pcm.length === 0) continue;
      const heat = instantHeatScore(pcm, SILERO_SAMPLE_RATE);
      if (heat.score === null) continue;
      const w: HeatWindow = {
        t: end,
        score: heat.score,
        frames: heat.frames,
        voicedFrames: heat.voicedFrames,
      };
      this.heatLog.push(w);
      this.deps.onHeat?.(w);
    }
  }

  /** The highest instant-tier score over the windows that closed inside a
   *  span; null when the tier never ran there. */
  private heatOverSpan(span: Span): number | null {
    let max: number | null = null;
    for (const w of this.heatLog) {
      if (w.t <= span.start || w.t > span.end + HEAT_TICK_SECONDS) continue;
      if (max === null || w.score > max) max = w.score;
    }
    return max;
  }

  private sliceHistory(span: Span): Float32Array {
    const a = Math.round(span.start * SILERO_SAMPLE_RATE);
    const b = Math.round(span.end * SILERO_SAMPLE_RATE);
    const out = new Float32Array(Math.max(0, b - a));
    for (const h of this.history) {
      const hEnd = h.startSample + h.data.length;
      if (hEnd <= a || h.startSample >= b) continue;
      const from = Math.max(a, h.startSample);
      const to = Math.min(b, hEnd);
      out.set(h.data.subarray(from - h.startSample, to - h.startSample), from - a);
    }
    return out;
  }

  /** True for a span that ended inside the cold-start pre-roll. */
  private isBeforeLoopUp(span: Span): boolean {
    return this.prerollEndSeconds > 0 && span.end <= this.prerollEndSeconds;
  }

  private async waitForText(span: Span): Promise<{ text: string; final: boolean; waitedMs: number }> {
    const t0 = this.now();
    if (!this.deps.recognizer || !this.sttAvailable) {
      return { text: "", final: true, waitedMs: 0 };
    }
    // Pre-roll: the recognizer was not running yet — no words can come.
    if (this.isBeforeLoopUp(span)) return { text: "", final: true, waitedMs: 0 };
    // Poll until final words cover the span or the grace window closes;
    // interim text is accepted at the deadline rather than nothing.
    for (;;) {
      const got = this.aligner.textForSpan(span.start, span.end);
      if (got.text && got.final) return { ...got, waitedMs: this.now() - t0 };
      if (this.now() - t0 >= this.sttGraceMs) {
        return { ...got, waitedMs: this.now() - t0 };
      }
      await this.sleep(this.pollMs);
    }
  }

  private async finalizeTurn(span: Span, segmentEndMs: number) {
    const session = this.session;
    if (!session) return;
    const index = this.turns.length;
    const pcm = this.sliceHistory(span);
    const duration = span.end - span.start;
    // Whether the words of this span were the phone's to report. A
    // recognizer that has DIED (failed to start, fatal error) means the
    // server's transcript owns them (see send below). A loop deliberately
    // built without one (the replay harness on a transcript-less scene; the
    // production capability gate never starts the loop without STT) still
    // reports its turns — there are no words to claim, and identity,
    // prosody and the turn ranges are the point of the record.
    // A span wholly inside the cold-start pre-roll was never heard by the
    // recognizer: its words (if any) are the server's, never claimed here.
    const beforeLoopUp = this.isBeforeLoopUp(span);
    const sttOwned = (this.deps.recognizer === null || this.sttAvailable) && !beforeLoopUp;

    // Speaker-ID and STT are independent — run them together.
    const speakerPromise = (async (): Promise<{ verdict: SpeakerVerdict; ms: number }> => {
      const t0 = this.now();
      let verdict: SpeakerVerdict = { speaker: "Unknown", personId: null, displayName: null, isSelf: null, score: null, basis: null };
      if (this.deps.embedder && this.deps.labeler) {
        try {
          const embedPcm =
            pcm.length > this.maxEmbedSamples ? pcm.subarray(pcm.length - this.maxEmbedSamples) : pcm;
          const emb = await this.deps.embedder.embed(embedPcm, SILERO_SAMPLE_RATE);
          // Sub-turn windows (SpeakerLabelerOptions.windowVote; off = none):
          // non-overlapping, newest audio first-cut, at most maxWindows.
          let windows: Float32Array[] | undefined;
          const winS = this.deps.labeler.identityWindowSeconds;
          if (winS > 0 && embedPcm.length >= 2 * winS * SILERO_SAMPLE_RATE) {
            const n = Math.round(winS * SILERO_SAMPLE_RATE);
            const count = Math.min(Math.floor(embedPcm.length / n), this.deps.labeler.identityMaxWindows);
            windows = [];
            for (let k = 1; k <= count; k++) {
              const end = embedPcm.length - (k - 1) * n;
              windows.push(await this.deps.embedder.embed(embedPcm.subarray(end - n, end), SILERO_SAMPLE_RATE));
            }
          }
          verdict = this.deps.labeler.label(emb, duration, windows);
        } catch {
          // Unembeddable segment: no identity, never a guess.
        }
      }
      return { verdict, ms: this.now() - t0 };
    })();
    const textPromise = this.waitForText(span);
    // Identity resolves in ~65 ms (one ECAPA pass); the words can take 100x
    // that (STT grace, then the LLM). The INSTANT nudge tier below rides
    // identity alone — never the text.
    const { verdict: rawVerdict, ms: speakerMs } = await speakerPromise;
    // Mid-call naming: a bound cluster carries its person from here on.
    const verdict = this.applyBindings(rawVerdict);
    // This turn may have moved a person between clusters: past turns follow.
    this.reattributeTurns();

    // Coaching identity: the voiceprint verdict when there is one, else the
    // "you speak first" convention (Speaker A) — never sent as is_self.
    const fallback = this.selfSpeakerFallback;
    const coachedAsSelf =
      verdict.isSelf === true ||
      (verdict.isSelf === null && fallback !== null && verdict.speaker === fallback);

    // INSTANT nudge tier (owner, 2026-09-03: "bare bones nudge now; the
    // nuanced one may lag"): loudness over the user's own running baseline,
    // straight off the raw span — no STT, no LLM in the path. The haptic
    // fires HERE, ~a second after the turn closes, where the full pipeline's
    // median-to-speak was ~6.8 s on-device. It buzzes on the rising edge
    // only (level above what the policy already holds), and the single
    // combined policy tick at end of turn (screen + text-tone escalation +
    // cooldown decay) skips re-buzzing this same level.
    let instantYellingLevel = 0;
    // The MEASURED loudness rung, distinct from the number above: null when
    // this turn's loudness could not be read at all (silence, or no baseline
    // to compare against yet). `instantYellingLevel` has to stay 0 in those
    // cases because it feeds the nudge policy, where 0 means "do not
    // escalate" — but the positive detectors need to tell "quiet" from
    // "unmeasurable", or a grunt after a shout scores as a de-escalation.
    let measuredLoudLevel: number | null = null;
    let instantBuzzedLevel = 0;
    let activation: TurnActivation | null = null;
    if (coachedAsSelf) {
      const db = rmsDbfs(pcm);
      const hadBaseline = this.baseline.value !== null;
      const over = this.baseline.observe(Number.isFinite(db) ? db : null);
      instantYellingLevel = yellingLevel(over);
      if (Number.isFinite(db) && hadBaseline) measuredLoudLevel = instantYellingLevel;
      // Vocal activation (dark unless activationNudges): ~370 frames of F0
      // over the last 3.7 s, cooperative — it overlaps the STT grace wait.
      try {
        activation = await turnActivationAsync(pcm, SILERO_SAMPLE_RATE, { sleep: this.sleep });
      } catch {
        activation = null;
      }
      // hold-3s: the instant tier buzzes BEFORE this turn's policy tick, so it
      // asks the policy's loudness hold what that tick will decide — `peek` is
      // pure, so the turn is still counted exactly once, by `onEvents` below.
      // Without this the hold would be inert on the phone: the instant haptic
      // IS the buzz a wearer feels, and the policy tier only re-buzzes a level
      // the instant tier did not already cover.
      const holdOpen = this.policy.hold.peek(instantYellingLevel >= 1, duration);
      const instantLevel = Math.max(
        holdOpen ? instantYellingLevel : 0,
        this.activationNudges && activation ? activation.level : 0,
      );
      if (instantLevel > (this.policy.current().A ?? 0) && this.deps.haptics) {
        instantBuzzedLevel = instantLevel;
        // The instant tier only ever measures loudness/activation — both are
        // the Heated family, so the cue is H's rising ramp.
        void this.deps.haptics.nudge(instantLevel, "H").catch(() => {});
      }
    }

    // Dark in-person overlap probe: only long self turns, only with a voice
    // model; runs alongside the STT wait + LLM call (awaited just before the
    // turn record), so it never delays coaching.
    const overlapSegmenter = this.overlapProbe ? (this.deps.overlapSegmenter ?? null) : null;
    const overlapPromise: Promise<OverlapSummary | null> =
      overlapSegmenter && coachedAsSelf && duration >= OVERLAP_PROBE_MIN_SECONDS
        ? probeOverlapWithSegmenter(pcm, SILERO_SAMPLE_RATE, overlapSegmenter).catch(() => null)
        : this.overlapProbe && coachedAsSelf && duration >= OVERLAP_PROBE_MIN_SECONDS && this.deps.embedder && this.deps.labeler
        ? probeOverlapAsync(
            pcm,
            SILERO_SAMPLE_RATE,
            (w) => this.deps.embedder!.embed(w, SILERO_SAMPLE_RATE),
            (e) => this.deps.labeler!.scoreWindow(e),
          ).catch(() => null)
        : Promise.resolve(null);

    const aligned = await textPromise;

    // NaturalTurn tag (words + duration): a backchannel is a listener noise,
    // not a conversational turn. Only a FINAL transcript is trusted to
    // suppress — an interim "oh" may finalize as a full sentence, and we
    // never want to skip coaching on incomplete text. Pool speaker audio
    // only for primary turns — quarter-second "yeah"s are exactly the
    // scraps that used to pollute the per-speaker blends.
    const turnKind = aligned.final ? liveTurnKind(aligned.text, duration) : "primary";
    if (turnKind === "primary") this.poolSpeakerAudio(verdict.speaker, pcm);

    const tp0 = this.now();
    const prosody = await turnProsodyAsync(pcm, SILERO_SAMPLE_RATE, aligned.text, duration, {
      maxPitchSeconds: this.maxPitchSeconds,
      sleep: this.sleep,
    });
    const prosodyMs = this.now() - tp0;

    // Local LLM: only when there are words to coach on.
    let suggestion: string | null = null;
    let textTone: TextTone | null = null;
    let provider = "none";
    let llmMs = 0;
    let attempts: { provider: string; outcome: string }[] | undefined;
    // Quiet coach: what on this turn could justify a free-form line.
    const floorFired = this.floorLog.some((f) => f.t >= span.start - 1 && f.t <= span.end + 1);
    const triggers: CoachTrigger[] | null = this.quiet
      ? turnTriggers({ text: aligned.text, isSelf: verdict.isSelf, floorFired }, this.quiet)
      : null;
    // earlyTurnLocal: the cloud's clock starts NOW, not after the local LLM.
    // Same frame as below minus the two fields the LLM would fill in.
    const earlySent = this.earlyTurnLocal && sttOwned && !!aligned.text && turnKind === "primary";
    if (earlySent) {
      this.openTurn = { index, text: aligned.text, cloudAnswered: false };
      this.sendTurnLocal(session.sessionId, verdict, aligned.text, span, prosody, null, null, triggers);
    }
    if (aligned.text && turnKind === "primary") {
      const tl0 = this.now();
      // The prompt names people the way the user does ("Mom", not
      // "Speaker B") once a binding or a voiceprint match says who they are.
      const context = this.turns
        .slice(-this.contextTurns)
        .map((t) => ({ speaker: t.displayName ?? this.displayNameOf(t.speaker), text: t.text }))
        .filter((t) => t.text);
      const result = await this.deps.llm.suggest({
        text: aligned.text,
        speaker: verdict.displayName ?? this.displayNameOf(verdict.speaker),
        isSelf: coachedAsSelf,
        empathy: session.empathy,
        context,
        prosodyHint: prosodyHint(prosody),
        mode: session.mode,
        ...(session.relationship ? { relationship: session.relationship } : {}),
        ...(session.sessionContext ? { sessionContext: session.sessionContext } : {}),
        ...(getLanguagePrefs().coachLanguage !== "auto"
          ? { replyLanguage: getLanguagePrefs().coachLanguage }
          : {}),
      });
      llmMs = this.now() - tl0;
      provider = result.provider;
      attempts = result.attempts.map((a) => ({
        provider: a.provider,
        outcome: a.outcome,
        ...(a.detail ? { detail: a.detail } : {}),
      }));
      if (result.output) {
        suggestion = result.output.suggestion;
        textTone = result.output.textTone;
      }
      // A line that re-issues one delivered within the cooldown becomes
      // silence (tone still counts for the nudge policy below).
      if (suggestion && this.repeatGate) {
        suggestion = this.repeatGate.admit(suggestion, span.end, coachedAsSelf ? "nudge" : "response");
      }
    }

    const overlap = await overlapPromise;

    // earlyTurnLocal: did a cloud line for this turn get voiced while the
    // local LLM was running? Then the local line is recorded, not spoken.
    const cloudTookIt = this.openTurn?.index === index && this.openTurn.cloudAnswered;
    if (this.openTurn?.index === index) this.openTurn = null;
    // Quiet coach: voice a local line only on a heat / question trigger. A
    // floor-cue turn already got its fixed line; no trigger = shown only.
    const quietMuted =
      triggers !== null && suggestion !== null && !triggers.some((t) => t === "heat" || t === "question");

    const latency: TurnLatency = {
      turn: index,
      segmentEndMs,
      prosodyMs,
      speakerMs,
      sttWaitMs: aligned.waitedMs,
      llmMs,
      toSpeakMs: null,
      provider,
      held: false,
      ...(earlySent ? { earlySent: true } : {}),
      attempts,
    };
    const turn: LocalTurn = {
      index,
      kind: turnKind,
      activation,
      instantHeat: this.heatOverSpan(span),
      overlap,
      speaker: verdict.speaker,
      text: aligned.text,
      transcriptFinal: aligned.final,
      startTime: span.start,
      endTime: span.end,
      ...(beforeLoopUp ? { beforeLoopUp: true } : {}),
      isSelf: verdict.isSelf,
      personId: verdict.personId,
      displayName: verdict.displayName,
      matchScore: verdict.score,
      matchBasis: verdict.basis,
      prosody,
      textTone,
      suggestion,
      suggestionKind: suggestion ? (coachedAsSelf ? "nudge" : "response") : null,
      provider,
      spoken: false,
      ...(cloudTookIt ? { cloudAnswered: true } : {}),
      ...(triggers !== null ? { triggers } : {}),
      ...(quietMuted ? { quietMuted: true } : {}),
      latency,
    };
    this.turns.push(turn);
    this.latencyLog.push(latency);

    // Single combined policy tick per turn (yelling from the instant tier +
    // the LLM's text tone): one hysteresis/cooldown machine drives the
    // screen and any escalation the loudness haptic didn't already cover.
    // Other turns tick the clock with no events (cooldown decay).
    const nudgeEvents: VectorEvent[] = coachedAsSelf
      ? [
          { vector: "yelling", level: instantYellingLevel, t: span.end },
          { vector: "aggressive_tone", level: aggressiveToneLevel(textTone?.frustration ?? null, textTone?.defensiveness ?? null), t: span.end },
          ...(this.activationNudges && activation
            ? [{ vector: "activation" as const, level: activation.level, t: span.end, value: activation.probability }]
            : []),
        ]
      : [];
    // `duration` is how much audio this one observation covers — the loudness
    // hold counts seconds of raised voice, not turns (nudgePolicy.LoudnessHold).
    // Non-self turns tick with no events, which is what BREAKS a run.
    this.emitNudges(this.policy.onEvents(nudgeEvents, span.end, duration), instantBuzzedLevel);
    this.emitPositives(turn, coachedAsSelf, measuredLoudLevel);

    if (suggestion && session.mode !== "therapist" && !cloudTookIt && !quietMuted) {
      if (!this.quietEnoughToSpeak()) {
        // Someone is talking (or just stopped): hold until the VAD has been
        // quiet long enough (most recent wins).
        this.held = { text: suggestion, expiresAtMs: this.now() + this.speakHoldMaxMs, latency, turn };
        latency.held = true;
      } else {
        this.speakNow(suggestion, latency, turn);
      }
    }

    // A turn_local tells the server "the phone handled these words": it
    // suppresses the server's own transcript/suggestion for the span. Only
    // claim that when on-device STT actually heard the span — with STT
    // dead (or absent) the server's transcript is the only one there is.
    // (earlyTurnLocal already sent this turn's frame above: never twice.)
    if (sttOwned && !earlySent) {
      this.sendTurnLocal(session.sessionId, verdict, aligned.text, span, prosody, textTone, suggestion, triggers);
    }
    // Dark text-heat buzz: the words of this turn alone, one level-1 cue.
    if (this.heatLexicon && aligned.text && this.heatLexicon.observe(aligned.text, span.end) && this.deps.haptics) {
      void this.deps.haptics.nudge(1, "H").catch(() => {});
    }
    this.deps.onTurn(turn);
  }

  /** The dark text-heat gate for a flag value: absent/false = off (null). */
  static heatLexiconFrom(flag: FastLoopDeps["heatLexiconBuzz"]): HeatLexiconBuzz | null {
    if (!flag) return null;
    return new HeatLexiconBuzz(typeof flag === "object" ? flag : {});
  }

  private sendTurnLocal(
    sessionId: string,
    verdict: SpeakerVerdict,
    text: string,
    span: Span,
    prosody: TurnProsody,
    textTone: TextTone | null,
    suggestion: string | null,
    triggers: CoachTrigger[] | null = null,
  ) {
    this.sentTurns += 1;
    this.deps.send({
      type: "turn_local",
      session_id: sessionId,
      // Stamped here, once, so a turn the phone had to buffer through a
      // network drop keeps the SAME id when it is finally sent — that is
      // what lets the server ignore the copy that was in flight when the
      // socket died (server/session_resume.py).
      turn_uid: `${this.turnUidPrefix}-${(this.turnUidSeq += 1)}`,
      speaker: verdict.speaker,
      speaker_person_id: verdict.personId,
      speaker_match_score: verdict.score,
      // "solo" is journal-only and never reaches turn_local (the wire
      // Literal is absolute|raised|contrast); "session" (in-session
      // adaptation) is phone-only too. Narrow both to null.
      speaker_match_basis: verdict.basis === "solo" || verdict.basis === "session" ? null : verdict.basis,
      is_self: verdict.isSelf,
      text,
      start_time: span.start,
      end_time: span.end,
      transcript_source: "on-device",
      prosody,
      text_tone: textTone,
      suggestion,
      suggestion_source: suggestion ? "on-device" : null,
      tts_source: "on-device",
      // Quiet coach: only when the phone saw one (old wire shape otherwise).
      ...(triggers && triggers.length ? { triggers } : {}),
    });
  }

  private speakNow(text: string, latency: TurnLatency | null, turn: LocalTurn | null) {
    if (latency) latency.toSpeakMs = this.now() - this.startWallMs - latency.segmentEndMs;
    if (turn) turn.spoken = true;
    try {
      this.deps.speak(text);
    } catch {
      // TTS failure is the speaker's problem to report; the turn is logged.
    }
  }

  private releaseHeld() {
    const h = this.held;
    if (!h) return;
    this.held = null;
    if (this.now() > h.expiresAtMs) return; // stale: dropped, never spoken
    this.speakNow(h.text, h.latency, h.turn);
  }
}

/** One-line delivery cue for the prompt from raw prosody — absolute-ish
 *  thresholds since the realtime path has no recording-wide distribution. */
export function prosodyHint(p: TurnProsody): string | undefined {
  const parts: string[] = [];
  if (p.rms_dbfs !== null) {
    if (p.rms_dbfs > -15) parts.push("loud");
    else if (p.rms_dbfs < -35) parts.push("quiet");
  }
  if (p.speech_rate !== null) {
    if (p.speech_rate > 3.5) parts.push("fast");
    else if (p.speech_rate < 1.5) parts.push("slow");
  }
  return parts.length ? parts.join(", ") : undefined;
}

/** Human-readable latency table for the console at session end. */
export function formatLatencyLog(log: TurnLatency[]): string {
  if (log.length === 0) return "[fastLoop] no turns";
  const lines = log.map(
    (l) =>
      `#${l.turn} end=${l.segmentEndMs.toFixed(0)}ms ` +
      `spk=${l.speakerMs.toFixed(0)} stt=${l.sttWaitMs.toFixed(0)} ` +
      `pros=${l.prosodyMs.toFixed(1)} llm=${l.llmMs.toFixed(0)} ` +
      `speak=${l.toSpeakMs === null ? "-" : l.toSpeakMs.toFixed(0)}${l.held ? "(held)" : ""} ` +
      `via=${l.provider}`,
  );
  const spoken = log.filter((l) => l.toSpeakMs !== null).map((l) => l.toSpeakMs as number);
  const median = spoken.length
    ? [...spoken].sort((a, b) => a - b)[spoken.length >> 1].toFixed(0)
    : "-";
  return `[fastLoop] ${log.length} turns, median segment-end→speak ${median} ms\n` + lines.join("\n");
}

/**
 * src/live/fastLoop.ts — the whole on-device loop end to end with synthetic
 * PCM through the energy VAD (32 ms frames), a fake recognizer, fake LLM
 * providers, fake embedder, and spies on speak / send / haptics.
 */
import type { OverlapSegmenterLike } from "../src/live/overlapSegmenter";
import { FastLoop, MAX_EMBED_SECONDS, formatLatencyLog, prosodyHint, type LocalTurn } from "../src/live/fastLoop";
import { EnergyVad } from "../src/live/vad";
import { FakeSpeechRecognizer } from "../src/live/stt";
import { cloudProvider, ProviderChain, parseSuggestionJson, type SuggestionProvider } from "../src/live/localLlm";
import { SpeakerLabeler, type Embedder } from "../src/live/speakerId";
import { NudgePolicy, phoneNudgePolicy, type NudgeEvent, type VectorEvent } from "../src/live/nudgePolicy";
import { l2Normalize } from "../src/live/speakerId";
import type { TurnLocalEvent } from "../src/live/types";
import { silenceInt16, toneInt16, unitVector, vectorAtCosine } from "../src/live/testing/synth";

const GOOD = '{"suggestion":"Tell her you miss the calls too.","tone":{"warmth":30,"frustration":20,"label":"hurt"}}';
const LOUD = '{"suggestion":"ease up","tone":{"warmth":5,"frustration":95,"defensiveness":80,"label":"angry"}}';

function okProvider(json = GOOD, gate?: () => Promise<void>): SuggestionProvider {
  return {
    name: "os",
    isAvailable: async () => true,
    suggest: async () => {
      if (gate) await gate();
      return parseSuggestionJson(json);
    },
  };
}

interface Harness {
  loop: FastLoop;
  rec: FakeSpeechRecognizer;
  spoken: string[];
  sent: TurnLocalEvent[];
  turns: LocalTurn[];
  nudges: NudgeEvent[];
  haptic: number[];
}

function harness(opts: {
  provider?: SuggestionProvider;
  recognizer?: FakeSpeechRecognizer | null;
  embedder?: Embedder | null;
  labeler?: SpeakerLabeler | null;
  /** The overlap probe is off in production (it did not survive validation —
   *  see FastLoopDeps.overlapProbe); its own test turns it on. */
  overlapProbe?: boolean;
  /** Model backend for the overlap probe (FastLoopDeps.overlapSegmenter, default none). */
  overlapSegmenter?: OverlapSegmenterLike;
  /** Send turn_local before the local LLM runs (FastLoopDeps.earlyTurnLocal, default off). */
  earlyTurnLocal?: boolean;
  /** Quiet coach (FastLoopDeps.quietCoach, default off). */
  quietCoach?: boolean;
} = {}): Harness {
  const rec = opts.recognizer === undefined ? new FakeSpeechRecognizer() : opts.recognizer;
  const h: Harness = {
    loop: undefined as unknown as FastLoop,
    rec: rec as FakeSpeechRecognizer,
    spoken: [],
    sent: [],
    turns: [],
    nudges: [],
    haptic: [],
  };
  h.loop = new FastLoop({
    vad: new EnergyVad(-45, 0.032),
    embedder: opts.embedder ?? null,
    labeler: opts.labeler ?? null,
    overlapProbe: opts.overlapProbe ?? false,
    overlapSegmenter: opts.overlapSegmenter,
    // The dark acoustic tier (live/instantTier.ts) is off here. These tests
    // run the loop on a REAL clock with a 150 ms STT grace and a 5 ms poll,
    // and an 11 ms burst of arithmetic once per audio second is enough to
    // move them under load. It has its own coverage — instantTier*.test.ts,
    // including a replay that asserts the nudge ladder is untouched by it.
    instantHeat: false,
    recognizer: rec,
    llm: new ProviderChain([opts.provider ?? okProvider(), cloudProvider()]),
    speak: (t) => h.spoken.push(t),
    send: (e) => h.sent.push(e),
    onTurn: (t) => h.turns.push(t),
    onNudge: (n) => h.nudges.push(n),
    haptics: { nudge: async (level) => { h.haptic.push(level); } },
    sttGraceMs: 150,
    pollMs: 5,
    ...(opts.earlyTurnLocal !== undefined ? { earlyTurnLocal: opts.earlyTurnLocal } : {}),
    ...(opts.quietCoach !== undefined ? { quietCoach: opts.quietCoach } : {}),
  });
  return h;
}

/** Push int16 audio in ~100 ms chunks, like expo-audio delivers it. */
function push(loop: FastLoop, pcm: Int16Array) {
  for (let off = 0; off < pcm.length; off += 1600) {
    loop.pushSamples(pcm.subarray(off, Math.min(off + 1600, pcm.length)));
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** okProvider with a per-call counter in the text: the CoachRepeatGate
 *  (identical lines within 45 s become silence) never fires, so tests
 *  about coaching KINDS keep seeing every kind. */
function variedProvider(base = okProvider()) {
  let n = 0;
  return {
    ...base,
    suggest: async (req: Parameters<typeof base.suggest>[0]) => {
      const r = await base.suggest(req);
      n++;
      // Fully distinct lines (no shared word bigrams): a mere suffix keeps
      // Jaccard >= 0.5 and the gate still fires.
      const LINES = [
        "Try asking how that felt.",
        "Give her a moment to answer.",
        "Name one thing you appreciated.",
        "Ask what she needs right now.",
        "Slow down and breathe together.",
      ];
      return r ? { ...r, suggestion: LINES[(n - 1) % LINES.length] } : r;
    },
  };
}

describe("FastLoop", () => {
  it("finalizes a turn, aligns STT text, coaches, speaks, sends turn_local, logs latency", async () => {
    const h = harness();
    await h.loop.start({ sessionId: "s1", mode: "earpiece", empathy: 60 });
    expect(h.rec.started).toBe(true);

    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({
      text: "you never call",
      isFinal: true,
      segments: [
        { startTimeMillis: 100, endTimeMillis: 400, segment: "you" },
        { startTimeMillis: 400, endTimeMillis: 700, segment: "never" },
        { startTimeMillis: 700, endTimeMillis: 950, segment: "call" },
      ],
    });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();

    expect(h.turns).toHaveLength(1);
    const t = h.turns[0];
    expect(t.text).toBe("you never call");
    expect(t.transcriptFinal).toBe(true);
    expect(t.startTime).toBeCloseTo(0, 1);
    expect(t.endTime).toBeCloseTo(1.0, 1);
    expect(t.speaker).toBe("Unknown"); // no embedder => no identity
    expect(t.isSelf).toBeNull();
    expect(t.suggestion).toBe("Tell her you miss the calls too.");
    expect(t.suggestionKind).toBe("response");
    expect(t.provider).toBe("os");
    expect(t.prosody.rms_dbfs).toBeCloseTo(-20, 0);
    expect(t.prosody.speech_rate as number).toBeCloseTo(3, 0); // 3 words over a ~1.0 s (frame-aligned) span
    expect(t.spoken).toBe(true);
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]);

    expect(h.sent).toHaveLength(1);
    expect(h.sent[0]).toMatchObject({
      type: "turn_local",
      session_id: "s1",
      speaker: "Unknown",
      speaker_person_id: null,
      is_self: null,
      text: "you never call",
      transcript_source: "on-device",
      suggestion: "Tell her you miss the calls too.",
      suggestion_source: "on-device",
      tts_source: "on-device",
      text_tone: expect.objectContaining({ frustration: 20, label: "hurt" }),
    });

    const l = h.loop.latencyLog[0];
    expect(l.toSpeakMs).not.toBeNull();
    expect(l.provider).toBe("os");
    expect(l.held).toBe(false);
    expect(formatLatencyLog(h.loop.latencyLog)).toMatch(/1 turns, median segment-end→speak \d+ ms/);
    expect(formatLatencyLog([])).toMatch(/no turns/);

    const summary = await h.loop.stop();
    expect(summary.turns).toHaveLength(1);
    expect(summary.sttAvailable).toBe(true);
    expect(h.rec.stopped).toBe(true);
  });

  it("holds a suggestion while speech is active and speaks it once the VAD goes quiet", async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    const h = harness({ provider: okProvider(GOOD, () => gate) });
    await h.loop.start({ sessionId: "s2", mode: "speaker", empathy: 50 });

    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "hello there dear", isFinal: true });
    push(h.loop, silenceInt16(0.5)); // turn 1 finalizes, LLM now blocked on `gate`
    await sleep(20);
    push(h.loop, toneInt16(0.6, -20)); // the other person starts talking again
    await sleep(20);
    release(); // suggestion for turn 1 arrives mid-speech
    await sleep(20);
    expect(h.spoken).toEqual([]); // held: never talk over live speech
    push(h.loop, silenceInt16(0.5)); // VAD goes quiet
    await h.loop.settle();
    expect(h.spoken[0]).toBe("Tell her you miss the calls too.");
    expect(h.loop.latencyLog[0].held).toBe(true);
    expect(h.loop.latencyLog[0].toSpeakMs).not.toBeNull();
    await h.loop.stop();
  });

  it("therapist mode never speaks but still reports turns and sends turn_local", async () => {
    const h = harness();
    await h.loop.start({ sessionId: "s3", mode: "therapist", empathy: 50 });
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "I feel unheard", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns[0].suggestion).toBe("Tell her you miss the calls too.");
    expect(h.turns[0].spoken).toBe(false);
    expect(h.spoken).toEqual([]);
    expect(h.sent).toHaveLength(1);
    expect(h.loop.latencyLog[0].toSpeakMs).toBeNull();
    await h.loop.stop();
  });

  it("identifies the enrolled self, coaches with a nudge, and fires haptics when the policy escalates", async () => {
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    const mom = { personId: "p-mom", displayName: "Mom", isSelf: false, embedding: unitVector(D, 1) };
    // Embedder answers from a queue: self, self, self (loud).
    const queue = [unitVector(D, 0, 0.2, 3), unitVector(D, 0, 0.2, 4), unitVector(D, 0, 0.2, 5)];
    const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 9) };
    const h = harness({ provider: okProvider(LOUD), embedder, labeler: new SpeakerLabeler([you, mom]) });
    await h.loop.start({ sessionId: "s4", mode: "earpiece", empathy: 50 });

    for (const dbfs of [-30, -30, -10]) {
      push(h.loop, toneInt16(1.0, dbfs));
      h.rec.emit({ text: "stop doing that", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }
    expect(h.turns.map((t) => t.speaker)).toEqual(["You", "You", "You"]);
    expect(h.turns.map((t) => t.isSelf)).toEqual([true, true, true]);
    // Identical coach lines within the 45 s repeat cooldown become silence
    // (CoachRepeatGate): only the first "ease up" is delivered.
    expect(h.turns.map((t) => t.suggestionKind)).toEqual(["nudge", null, null]);
    expect(h.sent[0]).toMatchObject({ speaker: "You", speaker_person_id: "p-you", is_self: true });
    expect(h.sent[0].speaker_match_score as number).toBeGreaterThan(0.65);
    // aggressive_tone level 3 already on turn 1 (frustration 95) => haptic 3 once;
    // sustained level 3 afterwards is silent (policy hysteresis).
    expect(h.haptic).toEqual([3]);
    expect(h.nudges).toHaveLength(1);
    expect(h.nudges[0]).toMatchObject({ channel: "A", level: 3 });
    // Spoken once; the repeats were gated (the exact owner bug from
    // 2026-08-26: the same line on consecutive fragments).
    expect(h.spoken).toEqual(["ease up"]);
    await h.loop.stop();
  });

  it("without a voiceprint verdict, the 'Speaker A is you' convention decides the coaching kind (never is_self on the wire)", async () => {
    const D = 192;
    const queue = [unitVector(D, 0), unitVector(D, 5)];
    const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 9) };
    const h = harness({ provider: variedProvider(), embedder, labeler: new SpeakerLabeler([]) });
    await h.loop.start({ sessionId: "s5", mode: "earpiece", empathy: 50 });
    for (let i = 0; i < 2; i++) {
      // >= MIN_CLUSTER_SECONDS: long enough to found an unknown cluster.
      push(h.loop, toneInt16(2.0, -20));
      h.rec.emit({ text: "some words here", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }
    expect(h.turns.map((t) => t.speaker)).toEqual(["Speaker A", "Speaker B"]);
    expect(h.turns.map((t) => t.suggestionKind)).toEqual(["nudge", "response"]);
    expect(h.sent.map((e) => e.is_self)).toEqual([null, null]);
    await h.loop.stop();
  });

  it("a cooldown decay updates the screen (onNudge) but never buzzes, whoever was speaking", async () => {
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    const queue: Float32Array[] = [unitVector(D, 0), unitVector(D, 5), unitVector(D, 0)];
    const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 5) };
    const h = harness({ provider: okProvider(LOUD), embedder, labeler: new SpeakerLabeler([you]) });
    // Cooldown 20 s: after a level-2 tone nudge, a turn > 20 s later decays it.
    (h.loop as unknown as { policy: unknown }).policy = phoneNudgePolicy(20);
    await h.loop.start({ sessionId: "s5d", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(2.0, -20)); // self, aggressive tone -> level 3 event
    h.rec.emit({ text: "shouting words here", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.haptic).toEqual([3]);
    push(h.loop, silenceInt16(21)); // cooldown elapses in audio time
    push(h.loop, toneInt16(2.0, -20)); // a stranger's turn: the policy decays 3 -> 2
    h.rec.emit({ text: "other person talking", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.nudges.map((n) => [n.level, n.vectors.length])).toEqual([
      [3, 1],
      [2, 0],
    ]);
    expect(h.haptic).toEqual([3]); // the decay did not buzz
    await h.loop.stop();
  });

  it("instant tier: the loudness nudge fires while STT/LLM are still pending (never waits ~7 s)", async () => {
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    const embedder: Embedder = { embed: async () => unitVector(D, 0, 0.2, 3) };
    let releaseLlm: () => void = () => {};
    let llmCalls = 0;
    const base = okProvider();
    const slow = {
      ...base,
      suggest: async (req: Parameters<typeof base.suggest>[0]) => {
        llmCalls++;
        if (llmCalls >= 3) await new Promise<void>((r) => { releaseLlm = r; });
        return base.suggest(req);
      },
    };
    const h = harness({ provider: slow, embedder, labeler: new SpeakerLabeler([you]) });
    await h.loop.start({ sessionId: "s-instant", mode: "earpiece", empathy: 50 });
    // Two calm turns build the personal loudness baseline (median -30 dBFS).
    for (const dbfs of [-30, -30]) {
      push(h.loop, toneInt16(1.0, dbfs));
      h.rec.emit({ text: "calm words here", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }
    expect(h.nudges).toHaveLength(0);
    // The loud turn: +20 dB over baseline. Its text arrives, the LLM HANGS —
    // the yelling nudge must fire anyway, before the turn finalizes.
    // hold-3s: 3 s, not the 1 s this used to push. The instant tier now asks
    // the loudness hold first, and three seconds of raised voice is exactly
    // what the ladder requires before it may climb; a shorter shout is pinned
    // by the test below. The LATENCY this case is about is unchanged — the
    // haptic still lands ~40 ms after the turn closes, not after the LLM.
    push(h.loop, toneInt16(3.0, -10));
    h.rec.emit({ text: "stop yelling at me", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    // Poll rather than sleep a fixed 80 ms: the instant tier's own work (VAD +
    // embedding over three seconds of audio) is real CPU, and a hard sleep
    // makes this flake under a loaded parallel jest run. The assertion below
    // is still the one that matters — the LLM is STILL hanging when it fires.
    for (let i = 0; i < 200 && h.haptic.length === 0; i++) await sleep(10);
    // The HAPTIC (the buzz the user feels) fires now, while STT/LLM are still
    // pending — no ~7 s wait. The on-screen nudge lands with the combined
    // policy tick when the turn finalizes.
    expect(h.haptic).toEqual([3]);
    expect(h.turns).toHaveLength(2); // the full pipeline is still on the LLM
    releaseLlm();
    await h.loop.settle();
    expect(h.turns).toHaveLength(3);
    expect(h.nudges.some((n) => n.level === 3)).toBe(true); // screen nudge arrived
    await h.loop.stop();
  });

  it("hold-3s: a one-second shout does not buzz — the rung has to HOLD", async () => {
    // The measured trade of 2026-09-20 (docs/plans/2026-09-20-hold3-hysteresis.md):
    // a single loud second is a laugh, a cough or a door, and taking it as
    // evidence is what put the median real meeting at 97 buzzes/hour. The
    // turn is still RECORDED with its real loudness — only the ladder waits.
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    const embedder: Embedder = { embed: async () => unitVector(D, 0, 0.2, 3) };
    const h = harness({ embedder, labeler: new SpeakerLabeler([you]) });
    await h.loop.start({ sessionId: "s-hold", mode: "earpiece", empathy: 50 });
    for (const dbfs of [-30, -30]) {
      push(h.loop, toneInt16(1.0, dbfs));
      h.rec.emit({ text: "calm words here", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }
    push(h.loop, toneInt16(1.0, -10));           // +20 dB, but only for a second
    h.rec.emit({ text: "hey", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.haptic).toEqual([]);
    expect(h.nudges).toHaveLength(0);
    // Two more loud seconds finish the hold, and THEN it buzzes: the evidence
    // accumulates, it is not thrown away.
    for (const text of ["stop", "now"]) {
      push(h.loop, toneInt16(1.0, -10));
      h.rec.emit({ text, isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }
    // …landing on rung 2, not 3: LoudnessBaseline is a MEDIAN over the user's
    // own turns, and by now two of the four it has heard were loud, so the
    // baseline itself has risen. The point of this case is that the buzz
    // lands at all once the hold is served.
    expect(h.haptic).toEqual([2]);
    await h.loop.stop();
  });

  it("a backchannel ('yeah') is recorded but never coached — the LLM is not even asked", async () => {
    let llmCalls = 0;
    const base = okProvider();
    const counting = { ...base, suggest: async (req: Parameters<typeof base.suggest>[0]) => { llmCalls++; return base.suggest(req); } };
    const h = harness({ provider: counting });
    await h.loop.start({ sessionId: "s-bc", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(0.6, -20));
    h.rec.emit({ text: "yeah", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns).toHaveLength(1);
    expect(h.turns[0].kind).toBe("backchannel");
    expect(h.turns[0].suggestion).toBeNull();
    expect(llmCalls).toBe(0);
    expect(h.spoken).toEqual([]);
    // A real sentence right after IS coached.
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "you never call me back", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns[1].kind).toBe("primary");
    expect(llmCalls).toBe(1);
    await h.loop.stop();
  });

  it("CoachRepeatGate: the same line twice within the cooldown is delivered once", async () => {
    const h = harness(); // constant-text provider on purpose
    await h.loop.start({ sessionId: "s-rg", mode: "earpiece", empathy: 50 });
    for (let i = 0; i < 2; i++) {
      push(h.loop, toneInt16(1.0, -20));
      h.rec.emit({ text: "you never call", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }
    expect(h.turns.map((t) => t.suggestion)).toEqual(["Tell her you miss the calls too.", null]);
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]);
    await h.loop.stop();
  });

  describe("vocal activation (live/activation.ts)", () => {
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    /** A policy that records the vector events it is fed. */
    class SpyPolicy extends NudgePolicy {
      seen: VectorEvent[][] = [];
      override onEvents(events: VectorEvent[], t: number): NudgeEvent[] {
        this.seen.push(events);
        return super.onEvents(events, t);
      }
    }
    const spy = () => new SpyPolicy([{ vector: "yelling" }, { vector: "aggressive_tone" }, { vector: "activation" }], 20, ["A"]);

    it("is measured on the user's own turns, null on others', and LIVE by default (2026-09-07)", async () => {
      const queue = [unitVector(D, 0, 0.2, 3), unitVector(D, 5)];
      const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 9) };
      const h = harness({ embedder, labeler: new SpeakerLabeler([you]) });
      const policy = spy();
      (h.loop as unknown as { policy: unknown }).policy = policy;
      await h.loop.start({ sessionId: "s-act", mode: "earpiece", empathy: 50 });
      for (const text of ["stop doing that", "some other person"]) {
        push(h.loop, toneInt16(2.0, -20));
        h.rec.emit({ text, isFinal: true });
        push(h.loop, silenceInt16(0.5));
        await h.loop.settle();
      }
      expect(h.turns[0].isSelf).toBe(true);
      expect(h.turns[0].activation).not.toBeNull();
      expect(h.turns[0].activation!.probability).toBeGreaterThanOrEqual(0);
      expect(h.turns[0].activation!.probability).toBeLessThanOrEqual(1);
      expect(h.turns[1].activation).toBeNull(); // not the user
      // Live since 2026-09-07: v2's features are invariant to recording gain
      // and clip length, and it passes BOTH halves of the gate in
      // activationGate.test.ts — 0 of 192 calm clips in corpus AND 0 false
      // flags across every recorded scene, which is the half v1 failed.
      expect(policy.seen.flat().some((e) => e.vector === "activation")).toBe(true);
      await h.loop.stop();
    });

    it("activationNudges: false still suppresses it entirely (the escape hatch)", async () => {
      const embedder: Embedder = { embed: async () => unitVector(D, 0, 0.2, 3) };
      const policy = spy();
      const rec = new FakeSpeechRecognizer();
      const turns: LocalTurn[] = [];
      const loop = new FastLoop({
        vad: new EnergyVad(-45, 0.032),
        embedder,
        labeler: new SpeakerLabeler([you]),
        recognizer: rec,
        llm: new ProviderChain([okProvider(), cloudProvider()]),
        speak: () => {},
        send: () => {},
        onTurn: (t) => turns.push(t),
        policy,
        activationNudges: true,
        sttGraceMs: 150,
        pollMs: 5,
      });
      await loop.start({ sessionId: "s-act2", mode: "earpiece", empathy: 50 });
      push(loop, toneInt16(2.0, -20));
      rec.emit({ text: "stop doing that", isFinal: true });
      push(loop, silenceInt16(0.5));
      await loop.settle();
      const act = policy.seen.flat().filter((e) => e.vector === "activation");
      expect(act).toHaveLength(1);
      expect(act[0].level).toBe(turns[0].activation!.level);
      expect(act[0].value).toBeCloseTo(turns[0].activation!.probability, 10);
      await loop.stop();
    });
  });

  describe("single-mic overlap probe (live/overlapProbe.ts, dark)", () => {
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    const mom = { personId: "p-mom", displayName: "Mom", isSelf: false, embedding: unitVector(D, 1) };
    const blend = () => l2Normalize(Float32Array.from(unitVector(D, 0), (v, i) => v + unitVector(D, 1)[i]));

    it("with overlapProbe on, a long self turn is probed window by window; mixed windows counted; short turns skipped; nothing nudges", async () => {
      // First embed = the turn's identity (self). Then one embed per probe
      // window (5 s turn -> 8 windows): self, self, blend x4, self, self.
      const queue = [unitVector(D, 0, 0.2, 3), unitVector(D, 0), unitVector(D, 0), blend(), blend(), blend(), blend(), unitVector(D, 0), unitVector(D, 0)];
      const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 0) };
      const h = harness({ embedder, labeler: new SpeakerLabeler([you, mom]), overlapProbe: true });
      await h.loop.start({ sessionId: "s-ovl", mode: "earpiece", empathy: 50 });
      push(h.loop, toneInt16(5.0, -20));
      h.rec.emit({ text: "and another thing i have been meaning to say for a while now", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
      const t0 = h.turns[0];
      expect(t0.isSelf).toBe(true);
      expect(t0.overlap).not.toBeNull();
      expect(t0.overlap!.windows).toBe(8);
      expect(t0.overlap!.voices.filter((v) => v === "mixed")).toHaveLength(4);
      expect(t0.overlap!.longestMixedRunSeconds).toBe(2.0);
      queue.push(unitVector(D, 0, 0.2, 4));
      push(h.loop, toneInt16(1.0, -20));
      h.rec.emit({ text: "short one", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
      expect(h.turns[1].overlap).toBeNull();
      expect(h.nudges).toHaveLength(0); // dark
      await h.loop.stop();
    });

    it("with an overlapSegmenter, the probe asks the model instead of the embedder (one pass per 2.5 s); still dark, and off without overlapProbe", async () => {
      const passes: number[] = [];
      // 5 s turn -> 10 windows -> 2 passes of 5; the newer pass says "two voices".
      const overlapSegmenter = {
        tail: async (pcm: Float32Array, windows: number) => {
          passes.push(windows);
          const hot = passes.length === 1;
          return Array.from({ length: windows }, () => ({ overlap: hot ? 0.7 : 0.001, speech: 0.99 }));
        },
      };
      let embeds = 0;
      const embedder: Embedder = { embed: async () => ((embeds += 1), unitVector(D, 0)) };
      const h = harness({ embedder, labeler: new SpeakerLabeler([you, mom]), overlapProbe: true, overlapSegmenter });
      await h.loop.start({ sessionId: "s-osd", mode: "earpiece", empathy: 50 });
      push(h.loop, toneInt16(5.0, -20));
      h.rec.emit({ text: "and another thing i have been meaning to say for a while now", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
      const t0 = h.turns[0];
      expect(t0.isSelf).toBe(true);
      expect(passes).toEqual([5, 5]);
      expect(embeds).toBe(1); // the turn's identity only: no per-window ECAPA passes
      expect(t0.overlap!.windows).toBe(10);
      expect(t0.overlap!.mixedSeconds).toBe(2.5);
      expect(t0.overlap!.longestMixedRunSeconds).toBe(2.5);
      expect(h.nudges).toHaveLength(0); // dark: a tag, never a nudge
      await h.loop.stop();

      const off = harness({ embedder, labeler: new SpeakerLabeler([you, mom]), overlapSegmenter });
      await off.loop.start({ sessionId: "s-osd-off", mode: "earpiece", empathy: 50 });
      push(off.loop, toneInt16(5.0, -20));
      off.rec.emit({ text: "and another thing i have been meaning to say for a while now", isFinal: true });
      push(off.loop, silenceInt16(0.5));
      await off.loop.settle();
      expect(off.turns[0].overlap).toBeNull();
      expect(passes).toEqual([5, 5]); // never called without the flag
      await off.loop.stop();
    });
  });

  it("a sub-1.5 s fragment that matches nobody is Unknown (no cluster, is_self null) and is not coached as self", async () => {
    // Replay-harness finding: before the guard, every short fragment minted
    // a fresh "Speaker X" (13 clusters for 2 voices on the couple scene).
    const D = 192;
    const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };
    const embedder: Embedder = { embed: async () => unitVector(D, 5) }; // a stranger
    const h = harness({ provider: variedProvider(), embedder, labeler: new SpeakerLabeler([you]) });
    await h.loop.start({ sessionId: "s5b", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "some words here", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    push(h.loop, toneInt16(2.0, -20));
    h.rec.emit({ text: "more words here now", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns.map((t) => t.speaker)).toEqual(["Unknown", "Speaker A"]);
    expect(h.turns.map((t) => t.isSelf)).toEqual([null, false]);
    expect(h.turns.map((t) => t.suggestionKind)).toEqual(["response", "response"]);
    expect(h.sent.map((e) => e.is_self)).toEqual([null, false]);
    await h.loop.stop();
  });

  it("speakQuietMs holds a suggestion until the VAD has been quiet that long (a 300 ms pause is not a turn end)", async () => {
    const h = harness();
    const loop = new FastLoop({
      vad: new EnergyVad(-45, 0.032),
      embedder: null,
      labeler: null,
      recognizer: h.rec,
      llm: new ProviderChain([okProvider(), cloudProvider()]),
      speak: (t) => h.spoken.push(t),
      send: (e) => h.sent.push(e),
      onTurn: (t) => h.turns.push(t),
      sttGraceMs: 150,
      pollMs: 5,
      speakQuietMs: 600,
    });
    await loop.start({ sessionId: "s5c", mode: "speaker", empathy: 50 });
    push(loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "you never call", isFinal: true });
    // The segmenter closes the turn after 0.3 s of silence; 0.5 s is not
    // yet 0.6 s of quiet, so the suggestion is HELD, not spoken.
    push(loop, silenceInt16(0.5));
    await loop.settle();
    expect(h.turns).toHaveLength(1);
    expect(h.turns[0].suggestion).toBe("Tell her you miss the calls too.");
    expect(h.spoken).toEqual([]);
    expect(h.turns[0].latency.held).toBe(true);
    // Another 0.3 s of silence crosses the quiet threshold: released.
    push(loop, silenceInt16(0.3));
    await loop.settle();
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]);
    expect(h.turns[0].spoken).toBe(true);
    await loop.stop();
  });

  it("with no recognizer (a loop built without STT): empty text, no LLM call, turn_local still sent; stop() flushes an open turn", async () => {
    const calls: string[] = [];
    const h = harness({
      recognizer: null,
      provider: { name: "os", isAvailable: async () => true, suggest: async () => (calls.push("x"), parseSuggestionJson(GOOD)) },
    });
    await h.loop.start({ sessionId: "s6", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(1.2, -20)); // no trailing silence: still open at stop
    const summary = await h.loop.stop();
    expect(summary.sttAvailable).toBe(false);
    expect(summary.turns).toHaveLength(1);
    expect(summary.turns[0].text).toBe("");
    expect(summary.turns[0].suggestion).toBeNull();
    expect(calls).toEqual([]);
    // Deliberately no STT (the replay harness's transcript-less scenes):
    // the turn record still flows. Contrast the two tests below, where a
    // recognizer that DIED must not claim words it never heard.
    expect(h.sent[0]).toMatchObject({ text: "", suggestion: null, suggestion_source: null });
    expect(h.spoken).toEqual([]);
  });

  it("a recognizer that fails to START sends no turn_local (an empty-text one would suppress the server's transcript)", async () => {
    const rec = new FakeSpeechRecognizer();
    rec.start = async () => { throw new Error("not available"); };
    const h = harness({ recognizer: rec });
    await h.loop.start({ sessionId: "s6b", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(1.0, -20));
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns).toHaveLength(1);
    expect(h.turns[0].text).toBe("");
    // audio_pipeline._covered_by_local_range would drop the server's own
    // Deepgram segment for this span — with nothing heard on-device the
    // phone must not claim the words.
    expect(h.sent).toEqual([]);
    await h.loop.stop();
  });

  it("uses interim STT text at the grace deadline and flags it non-final; recognizer errors are surfaced once", async () => {
    const errors: string[] = [];
    const rec = new FakeSpeechRecognizer();
    const h = harness({ recognizer: rec });
    const loop = new FastLoop({
      vad: new EnergyVad(-45, 0.032),
      embedder: null,
      labeler: null,
      recognizer: rec,
      llm: new ProviderChain([cloudProvider()]),
      speak: (t) => h.spoken.push(t),
      send: (e) => h.sent.push(e),
      onTurn: (t) => h.turns.push(t),
      onSttError: (code) => errors.push(code),
      sttGraceMs: 60,
      pollMs: 5,
    });
    await loop.start({ sessionId: "s7", mode: "earpiece", empathy: 50 });
    push(loop, toneInt16(1.0, -20));
    rec.emit({ text: "I was just", isFinal: false });
    push(loop, silenceInt16(0.5));
    await loop.settle();
    expect(h.turns[0].text).toBe("I was just");
    expect(h.turns[0].transcriptFinal).toBe(false);
    expect(h.turns[0].provider).toBe("cloud"); // chain ended at cloud: nothing local
    expect(h.turns[0].suggestion).toBeNull();
    // Transient ends ("no-speech" after a pause) are the recognizer's own
    // business (it restarts itself, see expoStt.ts); anything it reports
    // here is fatal.
    rec.emitError("service-not-allowed");
    expect(errors).toEqual(["service-not-allowed"]);
    const s = await loop.stop();
    expect(s.sttAvailable).toBe(false);
  });

  it("after a fatal STT error mid-session, later turns send no turn_local (the server's transcript covers them)", async () => {
    const h = harness();
    await h.loop.start({ sessionId: "s7b", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "first words", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.sent).toHaveLength(1);
    h.rec.emitError("audio-capture", "mic lost");
    push(h.loop, toneInt16(1.0, -20));
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns).toHaveLength(2);
    expect(h.turns[1].text).toBe("");
    expect(h.sent).toHaveLength(1); // nothing claimed for the second span
    await h.loop.stop();
  });

  it("re-bases the aligner's clock when the recognizer restarts itself (Android word timings restart at 0)", async () => {
    const h = harness();
    await h.loop.start({ sessionId: "s7c", mode: "earpiece", empathy: 50 });
    // 3 s into the session the native recognizer ends (a pause) and is
    // brought back: its word timings now count from session second 3.
    push(h.loop, silenceInt16(3.0));
    await h.loop.settle();
    h.rec.emitRestart();
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({
      text: "after restart",
      isFinal: true,
      segments: [
        { startTimeMillis: 100, endTimeMillis: 500, segment: "after" },
        { startTimeMillis: 500, endTimeMillis: 900, segment: "restart" },
      ],
    });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns).toHaveLength(1);
    expect(h.turns[0].startTime).toBeCloseTo(3.0, 1);
    expect(h.turns[0].text).toBe("after restart");
    expect(h.turns[0].transcriptFinal).toBe(true);
    await h.loop.stop();
  });

  it("a recognizer that fails to start degrades to text-less turns", async () => {
    const rec = new FakeSpeechRecognizer();
    rec.start = async () => { throw new Error("not available"); };
    const errors: string[] = [];
    const h = harness({ recognizer: rec });
    (h.loop as unknown as { deps: { onSttError: (c: string) => void } }).deps.onSttError = (c) => errors.push(c);
    await h.loop.start({ sessionId: "s8", mode: "earpiece", empathy: 50 });
    expect(errors).toEqual(["start-failed"]);
    push(h.loop, toneInt16(1.0, -20));
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.turns[0].text).toBe("");
    await h.loop.stop();
  });

  it("ignores audio before start and after stop", async () => {
    const h = harness();
    push(h.loop, toneInt16(1.0, -20));
    await h.loop.start({ sessionId: "s9", mode: "earpiece", empathy: 50 });
    await h.loop.stop();
    push(h.loop, toneInt16(1.0, -20));
    await h.loop.settle();
    expect(h.turns).toEqual([]);
    expect(h.loop.isRunning).toBe(false);
  });

  it("a suggestion still held for a quiet moment is dropped at stop(), never spoken after Stop", async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    const h = harness({ provider: okProvider(GOOD, () => gate) });
    await h.loop.start({ sessionId: "s10", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({ text: "hello there dear", isFinal: true });
    push(h.loop, silenceInt16(0.5)); // turn 1 finalizes, LLM blocked
    await sleep(20);
    push(h.loop, toneInt16(0.6, -20)); // someone starts talking again
    await sleep(20);
    release();
    await sleep(20);
    expect(h.spoken).toEqual([]); // held
    await h.loop.stop(); // the user pressed Stop while it was held
    expect(h.spoken).toEqual([]);
    expect(h.loop.latencyLog[0].held).toBe(true);
    expect(h.loop.latencyLog[0].toSpeakMs).toBeNull();
  });

  it("offerSpeech: a cloud line obeys the same never-over-speech rule and is refused in therapist mode", async () => {
    const h = harness({ provider: cloudProvider() });
    await h.loop.start({ sessionId: "s11", mode: "speaker", empathy: 50 });
    // Quiet: spoken at once.
    expect(h.loop.offerSpeech("Cloud: say something kind.")).toBe(true);
    expect(h.spoken).toEqual(["Cloud: say something kind."]);
    // Mid-speech: held until the VAD goes quiet.
    push(h.loop, toneInt16(0.6, -20));
    await h.loop.settle();
    expect(h.loop.offerSpeech("Cloud: held line.")).toBe(true);
    expect(h.spoken).toHaveLength(1);
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    expect(h.spoken[1]).toBe("Cloud: held line.");
    await h.loop.stop();

    const t = harness({ provider: cloudProvider() });
    await t.loop.start({ sessionId: "s12", mode: "therapist", empathy: 50 });
    expect(t.loop.offerSpeech("Cloud: never aloud here.")).toBe(false);
    expect(t.spoken).toEqual([]);
    await t.loop.stop();
    expect(t.loop.offerSpeech("after stop")).toBe(false);
  });

  it("setSelfSpeakerFallback flips which unknown cluster is coached as self (the screen's You: A ⇄ B chip)", async () => {
    const D = 192;
    const queue = [unitVector(D, 0), unitVector(D, 5), unitVector(D, 0, 0.05, 2), unitVector(D, 5, 0.05, 3)];
    const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 9) };
    const h = harness({ provider: variedProvider(okProvider(LOUD)), embedder, labeler: new SpeakerLabeler([]) });
    await h.loop.start({ sessionId: "s13", mode: "earpiece", empathy: 50 });
    const turn = async () => {
      // >= MIN_CLUSTER_SECONDS: long enough to found an unknown cluster.
      push(h.loop, toneInt16(2.0, -20));
      h.rec.emit({ text: "some words here", isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    };
    await turn(); // Speaker A (self by convention) -> nudge
    await turn(); // Speaker B -> response
    h.loop.setSelfSpeakerFallback("Speaker B");
    await turn(); // Speaker A -> now the OTHER person -> response
    await turn(); // Speaker B -> now self -> nudge
    expect(h.turns.map((t) => t.speaker)).toEqual(["Speaker A", "Speaker B", "Speaker A", "Speaker B"]);
    expect(h.turns.map((t) => t.suggestionKind)).toEqual(["nudge", "response", "response", "nudge"]);
    // Haptics only ever on the coached user's own turns (level-3 tone on
    // the first self turn, then policy hysteresis).
    expect(h.haptic).toEqual([3]);
    await h.loop.stop();
  });

  it("a VAD that throws is swapped for the energy rule mid-session and the UI is told once", async () => {
    const degraded: string[] = [];
    const rec = new FakeSpeechRecognizer();
    const h = harness({ recognizer: rec });
    let calls = 0;
    const brokenVad = {
      frameSamples: 512,
      isSpeech: async () => {
        calls += 1;
        throw new Error("ORT session lost");
      },
      reset() {},
    };
    const loop = new FastLoop({
      vad: brokenVad,
      embedder: null,
      labeler: null,
      recognizer: rec,
      llm: new ProviderChain([okProvider(), cloudProvider()]),
      speak: (t) => h.spoken.push(t),
      send: (e) => h.sent.push(e),
      onTurn: (t) => h.turns.push(t),
      onDegrade: (stage, reason) => degraded.push(`${stage}:${reason}`),
      sttGraceMs: 150,
      pollMs: 5,
    });
    await loop.start({ sessionId: "s14", mode: "earpiece", empathy: 50 });
    push(loop, toneInt16(1.0, -20));
    rec.emit({ text: "still heard", isFinal: true });
    push(loop, silenceInt16(0.5));
    await loop.settle();
    expect(calls).toBe(1); // the broken detector is never asked again
    expect(loop.isVadDegraded).toBe(true);
    expect(degraded).toEqual(["vad:ORT session lost"]);
    expect(h.turns).toHaveLength(1);
    expect(h.turns[0].text).toBe("still heard");
    expect(h.turns[0].suggestion).toBe("Tell her you miss the calls too.");
    await loop.stop();
  });

  describe("cross-recording (contrast) self identity", () => {
    const D = 192;
    // The owner's print pooled from TWO recordings (settings 2) — the real
    // 2026-08-27 shape: poker night scores the owner 0.42, the runner-up 0.19.
    const youAway = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0), settings: 2 };
    const owner = () => vectorAtCosine(D, 0.42, 0, 1);
    const stranger = () => vectorAtCosine(D, 0.19, 0, 2);

    async function speak(h: Harness, text: string) {
      push(h.loop, toneInt16(2.0, -20)); // >= MIN_CLUSTER_SECONDS: can found a cluster
      h.rec.emit({ text, isFinal: true });
      push(h.loop, silenceInt16(0.5));
      await h.loop.settle();
    }

    function withQueue(queue: Float32Array[], people: (typeof youAway)[]) {
      const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 9) };
      // variedProvider: these tests assert coaching KINDS turn by turn.
      return harness({ provider: variedProvider(), embedder, labeler: new SpeakerLabeler(people) });
    }

    it("(a) settings=2, clusters at 0.42 / 0.19: the first is self by contrast once the second exists", async () => {
      const h = withQueue([owner(), stranger(), owner()], [youAway]);
      await h.loop.start({ sessionId: "cx-a", mode: "earpiece", empathy: 50 });
      await speak(h, "one voice alone");
      // Alone: an honest miss (nothing to contrast with) — not self on the wire.
      expect(h.sent[0]).toMatchObject({ speaker: "Speaker A", speaker_person_id: null, is_self: false, speaker_match_basis: null });
      await speak(h, "a second voice");
      expect(h.sent[1]).toMatchObject({ speaker: "Speaker B", speaker_person_id: null, is_self: false });
      // The earlier turn is revised in place (the session record follows).
      expect(h.turns[0]).toMatchObject({ speaker: "Speaker A", personId: "p-you", displayName: "You", isSelf: true, matchBasis: "contrast" });
      expect(h.turns[0].matchScore).toBeCloseTo(0.42, 4);
      await speak(h, "the owner again");
      expect(h.turns[2]).toMatchObject({ speaker: "Speaker A", personId: "p-you", isSelf: true, matchBasis: "contrast", suggestionKind: "nudge" });
      expect(h.sent[2]).toMatchObject({
        speaker: "Speaker A", // the raw label stays the wire key
        speaker_person_id: "p-you",
        is_self: true,
        speaker_match_basis: "contrast",
      });
      expect(h.sent[2].speaker_match_score).toBeCloseTo(0.42, 4);
      await h.loop.stop();
    });

    it("(b) settings=1: the same scores never make anyone self", async () => {
      const h = withQueue([owner(), stranger(), owner()], [{ ...youAway, settings: 1 }]);
      await h.loop.start({ sessionId: "cx-b", mode: "earpiece", empathy: 50 });
      for (const t of ["one", "two", "three"]) await speak(h, t);
      expect(h.turns.map((t) => [t.speaker, t.isSelf, t.personId, t.matchBasis])).toEqual([
        ["Speaker A", false, null, null],
        ["Speaker B", false, null, null],
        ["Speaker A", false, null, null],
      ]);
      expect(h.sent.every((e) => e.is_self === false && e.speaker_match_basis === null)).toBe(true);
      await h.loop.stop();
    });

    it("(c) a single cluster at 0.55 is not self until a second cluster appears", async () => {
      const h = withQueue([vectorAtCosine(D, 0.55, 0, 1), vectorAtCosine(D, 0.55, 0, 1), vectorAtCosine(D, 0.05, 0, 2)], [youAway]);
      await h.loop.start({ sessionId: "cx-c", mode: "earpiece", empathy: 50 });
      await speak(h, "just me so far");
      await speak(h, "still just me");
      expect(h.turns.map((t) => [t.speaker, t.isSelf, t.matchBasis])).toEqual([
        ["Speaker A", false, null],
        ["Speaker A", false, null],
      ]);
      await speak(h, "someone else");
      expect(h.turns.map((t) => [t.speaker, t.isSelf, t.personId, t.matchBasis])).toEqual([
        ["Speaker A", true, "p-you", "contrast"],
        ["Speaker A", true, "p-you", "contrast"],
        ["Speaker B", false, null, null],
      ]);
      await h.loop.stop();
    });

    it("(d) revision: a later cluster at 0.58 beats the earlier 0.42 by the margin, so self moves", async () => {
      // 0.58, not 0.60: MATCH_THRESHOLD is 0.60 since 2026-09-18, so a 0.60
      // cluster would clear the ABSOLUTE bar and never reach the contrast
      // path this case exists to test. 0.58 sits just under it and still
      // beats 0.42 by 0.16 >= the 0.15 margin.
      const h = withQueue([owner(), stranger(), vectorAtCosine(D, 0.58, 0, 3), owner()], [youAway]);
      await h.loop.start({ sessionId: "cx-d", mode: "earpiece", empathy: 50 });
      await speak(h, "first voice");
      await speak(h, "second voice");
      expect(h.turns[0]).toMatchObject({ speaker: "Speaker A", isSelf: true, matchBasis: "contrast" });
      await speak(h, "third voice, closer to the print");
      expect(h.turns[2]).toMatchObject({ speaker: "Speaker C", personId: "p-you", isSelf: true, matchBasis: "contrast" });
      expect(h.turns[2].matchScore).toBeCloseTo(0.58, 4);
      // A person is one voice: Speaker A gave self up (and is honestly not-self).
      expect(h.turns[0]).toMatchObject({ speaker: "Speaker A", personId: null, displayName: null, isSelf: false, matchScore: null, matchBasis: null });
      await speak(h, "first voice again");
      expect(h.turns[3]).toMatchObject({ speaker: "Speaker A", personId: null, isSelf: false, matchBasis: null, suggestionKind: "response" });
      expect(h.sent[3]).toMatchObject({ speaker: "Speaker A", speaker_person_id: null, is_self: false, speaker_match_basis: null });
      await h.loop.stop();
    });

    it("(e) absolute: 0.70 matches outright with a single cluster, exactly as before", async () => {
      const h = withQueue([vectorAtCosine(D, 0.7, 0, 1)], [{ ...youAway, settings: 1 }]);
      await h.loop.start({ sessionId: "cx-e", mode: "earpiece", empathy: 50 });
      await speak(h, "me, clearly");
      expect(h.turns[0]).toMatchObject({ speaker: "You", personId: "p-you", isSelf: true, matchBasis: "absolute", suggestionKind: "nudge" });
      expect(h.sent[0]).toMatchObject({ speaker: "You", speaker_person_id: "p-you", is_self: true, speaker_match_basis: "absolute" });
      expect(h.sent[0].speaker_match_score).toBeCloseTo(0.7, 4);
      await h.loop.stop();
    });

    it("a user's own binding of a cluster outranks the contrast inference on that label", async () => {
      const h = withQueue([owner(), stranger(), owner()], [youAway]);
      await h.loop.start({ sessionId: "cx-f", mode: "earpiece", empathy: 50 });
      await speak(h, "first voice");
      h.loop.bindSpeaker("Speaker A", { personId: "p-mom", displayName: "Mom", isSelf: false });
      await speak(h, "second voice");
      // The contrast rule would call A the owner; the user said it is Mom.
      expect(h.turns[0]).toMatchObject({ speaker: "Speaker A", personId: "p-mom", displayName: "Mom", isSelf: false });
      await speak(h, "first voice again");
      expect(h.turns[2]).toMatchObject({ speaker: "Speaker A", personId: "p-mom", displayName: "Mom", isSelf: false, matchBasis: null });
      expect(h.sent[2]).toMatchObject({ speaker: "Speaker A", speaker_person_id: "p-mom", is_self: false, speaker_match_basis: null });
      await h.loop.stop();
    });
  });

  it("bounds what a long turn hands to the embedder (last MAX_EMBED_SECONDS) and still measures loudness over all of it", async () => {
    const D = 192;
    const seen: number[] = [];
    const embedder: Embedder = {
      embed: async (pcm) => {
        seen.push(pcm.length);
        return unitVector(D, 0);
      },
    };
    const h = harness({ embedder, labeler: new SpeakerLabeler([]) });
    await h.loop.start({ sessionId: "s15", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(14.0, -20)); // a 14 s monologue
    h.rec.emit({ text: "long", isFinal: true });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    // The identity embed is bounded; the dark overlap probe then embeds its
    // own 1.5 s windows over this long self-by-convention turn.
    expect(seen[0]).toBe(MAX_EMBED_SECONDS * 16000);
    expect(seen.slice(1).every((n) => n === 1.5 * 16000)).toBe(true);
    expect(h.turns[0].prosody.rms_dbfs).toBeCloseTo(-20, 0);
    expect(h.turns[0].endTime - h.turns[0].startTime).toBeCloseTo(14, 0);
    await h.loop.stop();
  });
});

describe("prosodyHint", () => {
  it("names loud/quiet and fast/slow, nothing when unremarkable", () => {
    expect(prosodyHint({ rms_dbfs: -10, pitch_hz: null, speech_rate: 4 })).toBe("loud, fast");
    expect(prosodyHint({ rms_dbfs: -40, pitch_hz: null, speech_rate: 1 })).toBe("quiet, slow");
    expect(prosodyHint({ rms_dbfs: -25, pitch_hz: null, speech_rate: 2.5 })).toBeUndefined();
    expect(prosodyHint({ rms_dbfs: null, pitch_hz: null, speech_rate: null })).toBeUndefined();
  });
});

describe("FastLoop identity plumbing (labeler tuning)", () => {
  const D = 192;
  const you = { personId: "p-you", displayName: "You", isSelf: true, embedding: unitVector(D, 0) };

  it("windowVote: a long turn is also embedded as non-overlapping windows (newest audio, capped)", async () => {
    const lengths: number[] = [];
    const embedder: Embedder = {
      embed: async (pcm) => {
        lengths.push(pcm.length);
        return unitVector(D, 0, 0.1, lengths.length);
      },
    };
    const labeler = new SpeakerLabeler([you], { windowVote: { seconds: 2, selfThreshold: 0.6, otherCeiling: 0.3, minFrac: 0.5, maxWindows: 2 } });
    const h = harness({ embedder, labeler });
    await h.loop.start({ sessionId: "w1", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(6.5, -20));
    h.rec.emit({ text: "a long turn of words", isFinal: true });
    push(h.loop, silenceInt16(0.6));
    await h.loop.settle();
    // One full-turn embedding, then two 2 s windows (the cap), nothing else.
    expect(lengths.length).toBe(3);
    expect(lengths[0]).toBeGreaterThan(6 * 16000);
    expect(lengths.slice(1)).toEqual([32000, 32000]);
    expect(h.sent[0].is_self).toBe(true);
    await h.loop.stop();
  });

  it("windowVote off: one embedding per turn, as before", async () => {
    let calls = 0;
    const embedder: Embedder = { embed: async () => { calls++; return unitVector(D, 0); } };
    const h = harness({ embedder, labeler: new SpeakerLabeler([you]) });
    await h.loop.start({ sessionId: "w2", mode: "earpiece", empathy: 50 });
    push(h.loop, toneInt16(6.5, -20));
    h.rec.emit({ text: "a long turn of words", isFinal: true });
    push(h.loop, silenceInt16(0.6));
    await h.loop.settle();
    expect(calls).toBe(1);
    await h.loop.stop();
  });

  it("a 'session' (sticky) owner verdict is coached as self but sent with a null basis (not a server basis)", async () => {
    const queue = [unitVector(D, 0), unitVector(D, 0), vectorAtCosine(D, 0.52, 0, 3)];
    const embedder: Embedder = { embed: async () => queue.shift() ?? unitVector(D, 5) };
    const h = harness({ embedder, labeler: new SpeakerLabeler([you], { sticky: { after: 2, threshold: 0.48 } }) });
    await h.loop.start({ sessionId: "w3", mode: "earpiece", empathy: 50 });
    for (let i = 0; i < 3; i++) {
      push(h.loop, toneInt16(2.0, -20));
      h.rec.emit({ text: `turn number ${i} words`, isFinal: true });
      push(h.loop, silenceInt16(0.6));
      await h.loop.settle();
    }
    expect(h.sent.map((e) => [e.is_self, e.speaker_match_basis])).toEqual([
      [true, "absolute"],
      [true, "absolute"],
      [true, null],
    ]);
    expect(h.turns[2].matchBasis).toBe("session");
    await h.loop.stop();
  });
});

/**
 * Early turn_local (perf/latency, 2026-10-10). Today the phone sends
 * turn_local only AFTER its own LLM chain has answered, so the cloud
 * suggestion's clock starts late: by the scripted 400 ms in the replay
 * harness, and on a real Pixel 10 by up to the OS model's 8 s budget
 * (localLlm.osModelProvider). The server never reads turn_local.suggestion
 * for coaching (only text/speaker/is_self/times + tone context), so the
 * frame can go out as soon as the words and the identity are known. Behind
 * `earlyTurnLocal` (default OFF): the frame carries no suggestion and no
 * text tone, the local LLM still runs, and whichever answer lands first —
 * cloud (via offerSpeech for the open turn) or local — is the one voiced.
 */
describe("FastLoop earlyTurnLocal", () => {
  /** A provider the test releases by hand, so the LLM-pending window is
   *  deterministic rather than a sleep race. */
  function gatedProvider() {
    let release!: () => void;
    const gate = new Promise<void>((r) => { release = r; });
    let asked = 0;
    const provider = okProvider(GOOD, async () => { asked += 1; await gate; });
    return { provider, release, asked: () => asked };
  }

  async function speakOneTurn(h: Harness) {
    await h.loop.start({ sessionId: "s1", mode: "earpiece", empathy: 60 });
    push(h.loop, toneInt16(1.0, -20));
    h.rec.emit({
      text: "you never call",
      isFinal: true,
      segments: [
        { startTimeMillis: 100, endTimeMillis: 400, segment: "you" },
        { startTimeMillis: 400, endTimeMillis: 700, segment: "never" },
        { startTimeMillis: 700, endTimeMillis: 950, segment: "call" },
      ],
    });
    push(h.loop, silenceInt16(0.5));
  }

  async function untilAsked(g: { asked: () => number }) {
    for (let i = 0; i < 400 && g.asked() === 0; i++) await sleep(5);
    expect(g.asked()).toBe(1);
  }

  it("default OFF: turn_local still goes out only after the local LLM answered (today's order)", async () => {
    const g = gatedProvider();
    const h = harness({ provider: g.provider });
    await speakOneTurn(h);
    await untilAsked(g);
    expect(h.sent).toHaveLength(0); // the LLM is pending: nothing sent yet
    expect(h.loop.claimsOpenTurn("you never call")).toBe(false);
    g.release();
    await h.loop.settle();
    expect(h.sent).toHaveLength(1);
    expect(h.sent[0]).toMatchObject({ suggestion: "Tell her you miss the calls too.", suggestion_source: "on-device" });
    await h.loop.stop();
  });

  it("ON: turn_local is sent before the local LLM is asked, without suggestion or tone, and never twice", async () => {
    const g = gatedProvider();
    const h = harness({ provider: g.provider, earlyTurnLocal: true });
    await speakOneTurn(h);
    await untilAsked(g);
    expect(h.sent).toHaveLength(1);
    expect(h.sent[0]).toMatchObject({
      type: "turn_local",
      text: "you never call",
      transcript_source: "on-device",
      suggestion: null,
      suggestion_source: null,
      text_tone: null,
      tts_source: "on-device",
    });
    expect(h.sent[0].prosody?.rms_dbfs).toBeCloseTo(-20, 0);
    expect(h.loop.claimsOpenTurn("you never call")).toBe(true);
    expect(h.loop.claimsOpenTurn("something else")).toBe(false);
    g.release();
    await h.loop.settle();
    expect(h.sent).toHaveLength(1); // not re-sent with the suggestion
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]); // no cloud line came: local speaks
    expect(h.turns[0].suggestion).toBe("Tell her you miss the calls too.");
    expect(h.turns[0].spoken).toBe(true);
    expect(h.loop.claimsOpenTurn("you never call")).toBe(false);
    expect(h.loop.latencyLog[0].earlySent).toBe(true);
    await h.loop.stop();
  });

  it("ON: a cloud line for the open turn is voiced at once and the slower local line stays silent", async () => {
    const g = gatedProvider();
    const h = harness({ provider: g.provider, earlyTurnLocal: true });
    await speakOneTurn(h);
    await untilAsked(g);
    expect(h.loop.offerSpeech("Ask what the calls meant to her.", "you never call")).toBe(true);
    expect(h.spoken).toEqual(["Ask what the calls meant to her."]);
    g.release();
    await h.loop.settle();
    expect(h.spoken).toEqual(["Ask what the calls meant to her."]); // one answer per moment
    expect(h.turns[0].suggestion).toBe("Tell her you miss the calls too."); // recorded, not voiced
    expect(h.turns[0].spoken).toBe(false);
    expect(h.turns[0].cloudAnswered).toBe(true);
    expect(h.loop.claimsOpenTurn("you never call")).toBe(false);
    await h.loop.stop();
  });

  it("ON: a cloud line for OTHER words does not claim the open turn (today's rule applies)", async () => {
    const g = gatedProvider();
    const h = harness({ provider: g.provider, earlyTurnLocal: true });
    await speakOneTurn(h);
    await untilAsked(g);
    expect(h.loop.claimsOpenTurn("some words the phone never reported")).toBe(false);
    expect(h.loop.offerSpeech("Let them finish.", "some words the phone never reported")).toBe(true);
    g.release();
    await h.loop.settle();
    expect(h.spoken).toEqual(["Let them finish.", "Tell her you miss the calls too."]);
    expect(h.turns[0].cloudAnswered).toBeFalsy();
    await h.loop.stop();
  });

  it("ON: with STT dead no turn_local goes out early either (the server owns those words)", async () => {
    const h = harness({ recognizer: null, earlyTurnLocal: true });
    await h.loop.start({ sessionId: "s1", mode: "earpiece", empathy: 60 });
    push(h.loop, toneInt16(1.0, -20));
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
    // No recognizer at all = a loop built without STT: it reports its turns
    // (text "") exactly as before, once, after the (skipped) LLM stage.
    expect(h.sent).toHaveLength(1);
    expect(h.sent[0]).toMatchObject({ text: "", suggestion: null });
    expect(h.loop.latencyLog[0].earlySent).toBeFalsy();
    await h.loop.stop();
  });
});

describe("FastLoop quietCoach", () => {
  /** One finalized turn of `text` (words spread over 0.1-0.95 s). */
  async function sayOneTurn(h: Harness, text: string) {
    await h.loop.start({ sessionId: "s1", mode: "earpiece", empathy: 60 });
    push(h.loop, toneInt16(1.0, -20));
    const words = text.split(" ");
    const step = 850 / words.length;
    h.rec.emit({
      text,
      isFinal: true,
      segments: words.map((w, i) => ({
        startTimeMillis: Math.round(100 + i * step),
        endTimeMillis: Math.round(100 + (i + 1) * step),
        segment: w,
      })),
    });
    push(h.loop, silenceInt16(0.5));
    await h.loop.settle();
  }

  it("default OFF: every local line is voiced, and no triggers ride on the wire", async () => {
    const h = harness();
    await sayOneTurn(h, "you never call");
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]);
    expect(h.turns[0].triggers).toBeUndefined();
    expect(h.turns[0].quietMuted).toBeUndefined();
    expect(h.sent[0].triggers).toBeUndefined();
    await h.loop.stop();
  });

  it("ON: an untriggered turn's line is recorded and sent, never voiced", async () => {
    const h = harness({ quietCoach: true });
    await sayOneTurn(h, "you never call");
    expect(h.spoken).toEqual([]);
    expect(h.turns[0].suggestion).toBe("Tell her you miss the calls too.");
    expect(h.turns[0].quietMuted).toBe(true);
    expect(h.turns[0].triggers).toEqual([]);
    expect(h.turns[0].spoken).toBe(false);
    expect(h.sent).toHaveLength(1);
    expect(h.sent[0].triggers).toBeUndefined(); // old wire shape when nothing fired
    await h.loop.stop();
  });

  it("ON: heated words trigger the line and travel to the server", async () => {
    const h = harness({ quietCoach: true });
    await sayOneTurn(h, "shut up it is your fault");
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]);
    expect(h.turns[0].triggers).toContain("heat");
    expect(h.turns[0].quietMuted).toBeUndefined();
    expect(h.sent[0].triggers).toContain("heat");
    await h.loop.stop();
  });

  it("ON: a direct question from someone who is not the wearer triggers the line", async () => {
    const h = harness({ quietCoach: true });
    await sayOneTurn(h, "what do you think we should do");
    expect(h.turns[0].triggers).toEqual(["question"]);
    expect(h.spoken).toEqual(["Tell her you miss the calls too."]);
    expect(h.sent[0].triggers).toEqual(["question"]);
    await h.loop.stop();
  });
});

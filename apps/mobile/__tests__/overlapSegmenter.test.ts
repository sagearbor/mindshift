/**
 * src/live/overlapSegmenter.ts — the overlapped-speech model backend for the
 * dark overlap probe: powerset read-out, the trailing-window pass, and the
 * turn-level probe. Pure logic with a scripted session; the real model is
 * scored in overlapSegmenterValidation.test.ts.
 */
import type { OnnxSession, OnnxTensor } from "../src/live/ort";
import {
  OSD_CONTEXT_SECONDS,
  OSD_SAMPLE_RATE,
  OSD_STRIDE_WINDOWS,
  OSD_THRESHOLD,
  PyannoteOverlapSegmenter,
  probeOverlapWithSegmenter,
  tailWindows,
  type OverlapSegmenterLike,
  type OverlapWindow,
} from "../src/live/overlapSegmenter";

const CLASSES = 7;

/** frames x 7 log-probabilities: each frame puts `p` on a two-speaker class
 *  when its window is listed in `overlapWindows`, else on one speaker. */
function logProbs(frames: number, windows: number, overlapWindows: number[], silentWindows: number[] = []): Float32Array {
  const out = new Float32Array(frames * CLASSES);
  const per = frames / windows;
  for (let f = 0; f < frames; f++) {
    const w = Math.min(windows - 1, Math.floor(f / per));
    const cls = silentWindows.includes(w) ? 0 : overlapWindows.includes(w) ? 4 : 1;
    for (let c = 0; c < CLASSES; c++) out[f * CLASSES + c] = Math.log(c === cls ? 0.94 : 0.01);
  }
  return out;
}

function fakeSession(reply: (samples: Float32Array) => { data: Float32Array; frames: number }) {
  const seen: Float32Array[] = [];
  const session: OnnxSession = {
    inputNames: ["x"],
    outputNames: ["y"],
    async run(feeds: Record<string, OnnxTensor>) {
      const x = feeds.x;
      expect(x.dims).toEqual([1, 1, OSD_CONTEXT_SECONDS * OSD_SAMPLE_RATE]);
      seen.push(Float32Array.from(x.data as Float32Array));
      const r = reply(x.data as Float32Array);
      return { y: { type: "float32", data: r.data, dims: [1, r.frames, CLASSES] } };
    },
    async release() {},
  };
  return { session, seen };
}

describe("tailWindows", () => {
  it("reads the LAST n half-second windows: p(two voices) and p(any voice)", () => {
    // 5 s -> 10 windows; windows 7 and 8 overlapped, window 9 silent.
    const y = logProbs(290, 10, [7, 8], [9]);
    const w = tailWindows(y, 290, CLASSES, 4, OSD_CONTEXT_SECONDS);
    expect(w).toHaveLength(4);
    expect(w[0].overlap).toBeLessThan(0.05); // window 6: one voice
    expect(w[0].speech).toBeGreaterThan(0.9);
    expect(w[1].overlap).toBeGreaterThan(0.9); // window 7
    expect(w[2].overlap).toBeGreaterThan(0.9); // window 8
    expect(w[3].overlap).toBeLessThan(0.05); // window 9: silence
    expect(w[3].speech).toBeLessThan(0.1);
  });

  it("never reads more windows than the chunk holds", () => {
    expect(tailWindows(logProbs(290, 10, []), 290, CLASSES, 99, OSD_CONTEXT_SECONDS)).toHaveLength(10);
  });
});

describe("PyannoteOverlapSegmenter", () => {
  it("left-pads short audio so the newest sample is always last, and feeds a fixed 5 s shape", async () => {
    const { session, seen } = fakeSession(() => ({ data: logProbs(290, 10, [9]), frames: 290 }));
    const seg = new PyannoteOverlapSegmenter(session);
    const pcm = new Float32Array(OSD_SAMPLE_RATE).fill(0.25); // 1 s
    const w = await seg.tail(pcm, 2);
    expect(seen[0].length).toBe(OSD_CONTEXT_SECONDS * OSD_SAMPLE_RATE);
    expect(seen[0][0]).toBe(0); // padding first
    expect(seen[0][seen[0].length - 1]).toBeCloseTo(0.25); // audio last
    expect(w).toHaveLength(2);
    expect(w[1].overlap).toBeGreaterThan(0.9);
  });

  it("keeps only the trailing 5 s of longer audio", async () => {
    const { session, seen } = fakeSession(() => ({ data: logProbs(290, 10, []), frames: 290 }));
    const pcm = new Float32Array(8 * OSD_SAMPLE_RATE);
    pcm[pcm.length - 1] = 0.5;
    pcm[0] = 0.9; // must be cut off
    await new PyannoteOverlapSegmenter(session).tail(pcm, 1);
    expect(seen[0][seen[0].length - 1]).toBeCloseTo(0.5);
    expect(Math.max(...Array.from(seen[0].subarray(0, 10)))).toBe(0);
  });
});

describe("probeOverlapWithSegmenter", () => {
  const scripted = (perWindow: (index: number) => OverlapWindow): { seg: OverlapSegmenterLike; calls: number[] } => {
    const calls: number[] = [];
    return {
      calls,
      seg: {
        async tail(pcm: Float32Array, windows: number) {
          calls.push(pcm.length);
          const lastWindow = Math.round(pcm.length / (0.5 * OSD_SAMPLE_RATE)) - 1;
          return Array.from({ length: windows }, (_, i) => perWindow(lastWindow - (windows - 1 - i)));
        },
      },
    };
  };

  it("one pass per 2.5 s of turn, windows in time order, mixed seconds and the longest run", async () => {
    // 6 s turn = 12 windows; windows 3,4,5 and 9 overlapped.
    const hot = new Set([3, 4, 5, 9]);
    const { seg, calls } = scripted((i) => ({ overlap: hot.has(i) ? 0.6 : 0.001, speech: 0.99 }));
    const s = await probeOverlapWithSegmenter(new Float32Array(6 * OSD_SAMPLE_RATE), OSD_SAMPLE_RATE, seg);
    expect(s).not.toBeNull();
    expect(calls).toHaveLength(Math.ceil(12 / OSD_STRIDE_WINDOWS)); // 3 passes, not 12
    expect(s!.windows).toBe(12);
    expect(s!.voices.map((v) => (v === "mixed" ? 1 : 0))).toEqual([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0]);
    expect(s!.mixedSeconds).toBe(2.0);
    expect(s!.longestMixedRunSeconds).toBe(1.5);
  });

  it("uses the DEV-tuned threshold, and calls a window with no voice unclear", async () => {
    const { seg } = scripted((i) => ({ overlap: i === 0 ? OSD_THRESHOLD + 0.001 : OSD_THRESHOLD - 0.001, speech: i === 1 ? 0.1 : 0.9 }));
    const s = await probeOverlapWithSegmenter(new Float32Array(1.5 * OSD_SAMPLE_RATE), OSD_SAMPLE_RATE, seg);
    expect(s!.voices).toEqual(["mixed", "unclear", "self"]);
  });

  it("probes only the last maxWindows of a very long turn, and nothing shorter than one window", async () => {
    const { seg, calls } = scripted(() => ({ overlap: 0, speech: 1 }));
    const s = await probeOverlapWithSegmenter(new Float32Array(60 * OSD_SAMPLE_RATE), OSD_SAMPLE_RATE, seg, { maxWindows: 10 });
    expect(s!.windows).toBe(10);
    expect(calls).toHaveLength(2);
    expect(await probeOverlapWithSegmenter(new Float32Array(1000), OSD_SAMPLE_RATE, seg)).toBeNull();
  });

  it("a failed pass is skipped, never guessed; all passes failing gives null", async () => {
    let n = 0;
    const flaky: OverlapSegmenterLike = {
      async tail(_pcm, windows) {
        n += 1;
        if (n === 1) throw new Error("session lost");
        return Array.from({ length: windows }, () => ({ overlap: 0.9, speech: 1 }));
      },
    };
    const s = await probeOverlapWithSegmenter(new Float32Array(5 * OSD_SAMPLE_RATE), OSD_SAMPLE_RATE, flaky);
    expect(s!.windows).toBe(5); // the newest 2.5 s was lost, the older 2.5 s survived
    const dead: OverlapSegmenterLike = { tail: async () => Promise.reject(new Error("gone")) };
    expect(await probeOverlapWithSegmenter(new Float32Array(5 * OSD_SAMPLE_RATE), OSD_SAMPLE_RATE, dead)).toBeNull();
  });

  it("refuses audio that is not 16 kHz", async () => {
    const { seg } = scripted(() => ({ overlap: 0, speech: 1 }));
    expect(await probeOverlapWithSegmenter(new Float32Array(48000), 48000, seg)).toBeNull();
  });
});

/**
 * Overlapped-speech model backend for the in-person overlap probe (DARK).
 *
 * `overlapProbe.ts` asks "were two people talking at once inside my turn?"
 * and, until now, answered with an embedding-distance heuristic that did not
 * survive measurement (FastLoopDeps.overlapProbe: 64% precision at 9% recall
 * on AMI). This file answers the same question with a model trained for it:
 * pyannote/segmentation-3.0 (MIT, 1.5 M parameters, 5.9 MB as ONNX). It
 * labels every ~17 ms frame of a mono 16 kHz chunk with one of 7 "powerset"
 * classes: nobody, one of three speakers, or one of the three PAIRS of
 * speakers. p(two voices) is the mass on the pair classes.
 *
 * Measured 2026-12-15 (scripts/recreplay/overlap_eval.py, 9 held-out
 * recordings with human speaker timing, exactly this read-out: trailing 5 s,
 * one pass per 2.5 s):
 *
 *     "overlap now" per 0.5 s window     F1 0.59  (precision 0.52, recall 0.69)
 *     the transcript baseline            F1 0.22  (speaker change, gap < 0.2 s)
 *     a coin at the same rate            F1 0.30
 *     sustained >= 2 s runs, tuned for 80% precision on DEV:
 *                                        69% right on held-out, and 4 false
 *                                        runs an hour on recordings with no
 *                                        overlap at all
 *
 * On the heuristic's own AMI test (__tests__/overlapSegmenterValidation.test.ts,
 * same windows, same truth): 63% precision at 32% recall where the heuristic
 * had 64% at 9%, and the best sustained-run rule is 71% right against 56%.
 *
 * So: clearly better than the heuristic and than anything the transcript
 * shows, and still BELOW the 80% bar set for telling someone they talked
 * over a person. It also does not say WHO overlapped whom, and on the replay
 * "moments" metric a wearer-turn trigger built on it did not beat "every
 * wearer turn". It therefore only fills the Developer-mode overlap tag;
 * nothing nudges on it.
 *
 * The model is NOT bundled. `scripts/export_overlap_segmenter_onnx.py`
 * writes it from the Hugging Face checkpoint; without a session the probe
 * is simply off (FastLoopDeps.overlapSegmenter is undefined by default).
 */
import { float32Tensor, type OnnxSession } from "./ort";
import type { OverlapSummary, WindowVoice } from "./overlapProbe";

export const OSD_SAMPLE_RATE = 16000;
/** Audio the model sees per pass. 5 s scored the same as its native 10 s on
 *  held-out audio (window F1 0.58 vs 0.58) at about a third of the cost. */
export const OSD_CONTEXT_SECONDS = 5;
export const OSD_WINDOW_SECONDS = 0.5;
/** Windows read from one pass (2.5 s): one model pass per 2.5 s of turn. */
export const OSD_STRIDE_WINDOWS = 5;
/** p(two voices) at/above which a window counts as overlapped. Tuned for
 *  window F1 on DEV (tmp/overnight-20261215/overlap-detector/prereg.json). */
export const OSD_THRESHOLD = 0.038;
/** Below this p(any voice) a non-overlapped window is "unclear", not "self". */
export const OSD_MIN_SPEECH = 0.5;
/** Probe at most the LAST this-many windows of a very long turn (30 s). */
export const OSD_MAX_WINDOWS = 60;
/** segmentation-3.0's powerset: class 0 = nobody, 1-3 = one speaker,
 *  4-6 = two speakers at once. */
export const OSD_CLASSES = 7;
const FIRST_OVERLAP_CLASS = 4;

export interface OverlapWindow {
  /** Mean p(two voices at once) over the window's frames. */
  overlap: number;
  /** Mean p(anyone speaking). */
  speech: number;
}

/** What the probe needs from a model; the real one is PyannoteOverlapSegmenter. */
export interface OverlapSegmenterLike {
  /** The last `windows` half-second windows of `pcm` (16 kHz mono), oldest first. */
  tail(pcm: Float32Array, windows: number): Promise<OverlapWindow[]>;
}

/**
 * Read the last `windows` half-second windows out of one chunk's output.
 * `logProbs` is frames x classes log-probabilities for a chunk of
 * `chunkSeconds`; frame boundaries are rounded exactly as the offline
 * evaluation does, so the numbers match it.
 */
export function tailWindows(
  logProbs: ArrayLike<number>,
  frames: number,
  classes: number,
  windows: number,
  chunkSeconds: number = OSD_CONTEXT_SECONDS,
  windowSeconds: number = OSD_WINDOW_SECONDS,
): OverlapWindow[] {
  const per = (frames / chunkSeconds) * windowSeconds;
  const n = Math.max(0, Math.min(windows, Math.floor(chunkSeconds / windowSeconds + 1e-9)));
  const out: OverlapWindow[] = [];
  for (let j = n - 1; j >= 0; j--) {
    const a = Math.max(0, Math.round(frames - (j + 1) * per));
    const b = Math.min(frames, Math.round(frames - j * per));
    let overlap = 0;
    let silence = 0;
    for (let f = a; f < b; f++) {
      const row = f * classes;
      silence += Math.exp(logProbs[row]);
      for (let c = FIRST_OVERLAP_CLASS; c < classes; c++) overlap += Math.exp(logProbs[row + c]);
    }
    const count = Math.max(1, b - a);
    out.push({ overlap: overlap / count, speech: 1 - silence / count });
  }
  return out;
}

/** pyannote/segmentation-3.0 over the shared ONNX seam (live/ort.ts). */
export class PyannoteOverlapSegmenter implements OverlapSegmenterLike {
  private readonly samples = OSD_CONTEXT_SECONDS * OSD_SAMPLE_RATE;

  constructor(private readonly session: OnnxSession) {}

  async tail(pcm: Float32Array, windows: number): Promise<OverlapWindow[]> {
    // Fixed 5 s shape (onnxruntime-react-native wants fixed shapes); short
    // audio is left-padded so the newest sample is always the last one.
    const input = new Float32Array(this.samples);
    const take = Math.min(pcm.length, this.samples);
    input.set(pcm.subarray(pcm.length - take), this.samples - take);
    const feeds = { [this.session.inputNames[0]]: float32Tensor(input, [1, 1, this.samples]) };
    const out = await this.session.run(feeds);
    const y = out[this.session.outputNames[0]];
    if (!y || y.dims.length !== 3) throw new Error("overlap segmenter: unexpected output shape");
    const frames = y.dims[1];
    const classes = y.dims[2];
    if (classes < OSD_CLASSES) throw new Error(`overlap segmenter: ${classes} classes, expected ${OSD_CLASSES}`);
    const usable = Math.min(windows, Math.floor(take / (OSD_WINDOW_SECONDS * OSD_SAMPLE_RATE) + 1e-9));
    return tailWindows(y.data as Float32Array, frames, classes, usable);
  }

  async release(): Promise<void> {
    await this.session.release().catch(() => {});
  }
}

export interface SegmenterProbeOptions {
  threshold?: number;
  maxWindows?: number;
}

/**
 * The overlap probe over one finished turn, with the model instead of the
 * embedding heuristic. Same result shape as `probeOverlapAsync`, so the turn
 * record and the Developer-mode tag do not care which backend ran. A window
 * is "mixed" when p(two voices) clears the threshold, otherwise "self" (the
 * probe only runs inside the wearer's own turn) or "unclear" when the model
 * hears no voice. One model pass per 2.5 s of turn, newest first; a failed
 * pass drops its windows (never a guess). Null when nothing could be read.
 */
export async function probeOverlapWithSegmenter(
  pcm: Float32Array,
  sampleRate: number,
  segmenter: OverlapSegmenterLike,
  opts: SegmenterProbeOptions = {},
): Promise<OverlapSummary | null> {
  if (sampleRate !== OSD_SAMPLE_RATE) return null;
  const threshold = opts.threshold ?? OSD_THRESHOLD;
  const per = OSD_WINDOW_SECONDS * sampleRate;
  const total = Math.floor(pcm.length / per + 1e-9);
  const wanted = Math.min(total, opts.maxWindows ?? OSD_MAX_WINDOWS);
  if (wanted < 1) return null;
  // Windows sit on a grid anchored at the turn's END (the newest audio).
  const voices: (WindowVoice | null)[] = new Array<WindowVoice | null>(wanted).fill(null);
  for (let done = 0; done < wanted; done += OSD_STRIDE_WINDOWS) {
    const n = Math.min(OSD_STRIDE_WINDOWS, wanted - done);
    const end = pcm.length - Math.round(done * per);
    try {
      const got = await segmenter.tail(pcm.subarray(0, end), n);
      for (let i = 0; i < got.length; i++) {
        const slot = wanted - done - got.length + i;
        const w = got[i];
        voices[slot] = w.overlap >= threshold ? "mixed" : w.speech >= OSD_MIN_SPEECH ? "self" : "unclear";
      }
    } catch {
      // Unreadable pass: its windows stay unknown and are left out below.
    }
  }
  const read = voices.filter((v): v is WindowVoice => v !== null);
  if (read.length === 0) return null;
  let mixed = 0;
  let run = 0;
  let longest = 0;
  for (const v of voices) {
    if (v === "mixed") {
      mixed += 1;
      run += 1;
      if (run > longest) longest = run;
    } else {
      run = 0; // an unread pass breaks a run: never bridge over a guess
    }
  }
  const r3 = (x: number) => Math.round(x * 1000) / 1000;
  return {
    windows: read.length,
    voices: read,
    mixedSeconds: r3(mixed * OSD_WINDOW_SECONDS),
    longestMixedRunSeconds: r3(longest * OSD_WINDOW_SECONDS),
  };
}

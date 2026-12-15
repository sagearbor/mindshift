/**
 * Is the overlapped-speech MODEL (src/live/overlapSegmenter.ts) good enough
 * to nudge on? Same corpus, same ground truth and same shipping bar as
 * overlapProbeValidation.test.ts, which scored the embedding heuristic at
 * 64% precision / 9% recall and kept it dark.
 *
 * AMI ES2002a (CC BY 4.0): per-speaker headset VAD gives true overlap; the
 * model hears only the MIXED mic. It is run exactly as the phone probe runs
 * it: trailing 5 s, one pass per 2.5 s, half-second windows.
 *
 * Two truths are scored, because they disagree and the answer depends on it:
 *   A. the heuristic test's own rule, on its own 1.5 s windows: a window one
 *      speaker leads (>= 0.75 s) in which someone else also spoke >= 0.5 s.
 *      Directly comparable with the heuristic's 64% / 9% and 56% ladder.
 *   B. strict co-activity: two headsets carrying speech energy in the SAME
 *      10 ms frames for >= 0.25 s of a half-second window. Much rarer (~4%)
 *      and harsher: people who talk over each other rarely peak together.
 * (Against AMI's word-time transcripts, the usual definition and the one
 * scripts/recreplay/overlap_eval.py uses, this meeting scores AUC 0.96; AMI
 * is one of the model's training corpora, so the held-out recordings in that
 * report are the numbers to trust: window precision 0.52, recall 0.69,
 * sustained runs 69% right.)
 *
 * Skips honestly without the corpus or the model:
 *   python tmp/ami-overlap/fetch.py
 *   python scripts/export_overlap_segmenter_onnx.py tmp/models/pyannote_segmentation_3_0.onnx
 */
import * as fs from "fs";
import * as path from "path";
import {
  OSD_SAMPLE_RATE,
  OSD_STRIDE_WINDOWS,
  OSD_THRESHOLD,
  OSD_WINDOW_SECONDS,
  PyannoteOverlapSegmenter,
  probeOverlapWithSegmenter,
} from "../src/live/overlapSegmenter";
import { readCorpusWavTo16k } from "../src/live/replay/corpusWav";
import { REPO_ROOT } from "../src/live/replay/sceneReplay";
import { nodeOrtSessionFactory } from "../src/live/testing/ortNode";

const MODEL =
  process.env.MINDSHIFT_OVERLAP_ONNX_PATH ?? path.join(REPO_ROOT, "tmp", "models", "pyannote_segmentation_3_0.onnx");
const MIX = path.join(REPO_ROOT, "tmp", "testaudio", "ES2002a.Mix-Headset.wav");
const GT = path.join(REPO_ROOT, "tmp", "ami-overlap", "ground_truth.json");
const have = fs.existsSync(MODEL) && fs.existsSync(MIX) && fs.existsSync(GT);
const maybe = have ? describe : describe.skip;

const SLICE_START_S = 240;
const SLICE_END_S = 660;

interface GroundTruth {
  hop_s: number;
  speakers: Record<string, [number, number][]>;
}

/** Seconds each speaker talked inside [a, b). */
function talk(gt: GroundTruth, a: number, b: number): number[] {
  return Object.values(gt.speakers).map((iv) =>
    iv.reduce((s, [x, y]) => s + Math.max(0, Math.min(b, y) - Math.max(a, x)), 0),
  );
}

/** Seconds of [a, b) during which at least two speakers were talking at the same instant. */
function twoVoiceSeconds(gt: GroundTruth, a: number, b: number): number {
  const step = 0.01;
  let both = 0;
  for (let t = a; t < b - 1e-9; t += step) {
    let n = 0;
    for (const iv of Object.values(gt.speakers)) {
      if (iv.some(([x, y]) => x <= t && t < y)) n += 1;
      if (n >= 2) break;
    }
    if (n >= 2) both += step;
  }
  return both;
}

interface Row {
  start: number;
  p: number;
  truth: boolean;
}

function prf(rows: Row[], thr: number) {
  const called = rows.filter((r) => r.p >= thr);
  const tp = called.filter((r) => r.truth).length;
  const pos = rows.filter((r) => r.truth).length;
  return { called: called.length, precision: tp / Math.max(1, called.length), recall: tp / Math.max(1, pos), base: pos / Math.max(1, rows.length) };
}

/** Sustained runs: >= `need` consecutive called windows; right when most of the run is true. */
function ladder(rows: Row[], thr: number, need: number, hop: number) {
  let runs = 0;
  let right = 0;
  let run: Row[] = [];
  const flush = () => {
    if (run.length >= need) {
      runs += 1;
      if (run.filter((r) => r.truth).length >= run.length / 2) right += 1;
    }
    run = [];
  };
  for (let i = 0; i < rows.length; i++) {
    const contiguous = i === 0 || Math.abs(rows[i].start - rows[i - 1].start - hop) < 1e-6;
    if (rows[i].p >= thr && contiguous) run.push(rows[i]);
    else {
      flush();
      if (rows[i].p >= thr) run = [rows[i]];
    }
  }
  flush();
  return { runs, right, precision: runs ? right / runs : 0 };
}

const THRESHOLDS = [OSD_THRESHOLD, 0.066, 0.1, 0.2, 0.3, 0.5];
const SHIP_BAR = 0.8;

maybe("overlapped-speech model vs real overlapping speech (AMI ES2002a)", () => {
  const gt: GroundTruth = have ? JSON.parse(fs.readFileSync(GT, "utf8")) : { hop_s: 0, speakers: {} };
  /** B: every half-second window, strict co-activity truth. */
  const strict: Row[] = [];
  /** A: the heuristic test's self-led 1.5 s windows (hop 0.5 s) and its cut-in truth. */
  const led: Row[] = [];
  let passMs = 0;
  let passes = 0;

  beforeAll(async () => {
    const session = await nodeOrtSessionFactory()(MODEL);
    const seg = new PyannoteOverlapSegmenter(session);
    const mix = readCorpusWavTo16k(MIX);
    const stride = OSD_STRIDE_WINDOWS * OSD_WINDOW_SECONDS;
    for (let end = SLICE_START_S + stride; end <= SLICE_END_S + 1e-9; end += stride) {
      const t0 = Date.now();
      const got = await seg.tail(mix.subarray(0, Math.round(end * OSD_SAMPLE_RATE)), OSD_STRIDE_WINDOWS);
      passMs += Date.now() - t0;
      passes += 1;
      got.forEach((w, i) => {
        const start = end - (got.length - i) * OSD_WINDOW_SECONDS;
        strict.push({ start, p: w.overlap, truth: twoVoiceSeconds(gt, start, start + OSD_WINDOW_SECONDS) >= OSD_WINDOW_SECONDS / 2 });
      });
    }
    await seg.release();
    for (let i = 0; i + 3 <= strict.length; i++) {
      const start = strict[i].start;
      const t = talk(gt, start, start + 1.5);
      const leader = t.indexOf(Math.max(...t));
      if (t[leader] < 0.75) continue; // nobody leads this window: the probe would not be judging it
      const other = Math.max(...t.filter((_, k) => k !== leader));
      led.push({ start, p: (strict[i].p + strict[i + 1].p + strict[i + 2].p) / 3, truth: other >= 0.5 });
    }
  }, 600_000);

  it("covers the slice and the meeting has realistic overlap", () => {
    expect(strict.length).toBe(Math.round((SLICE_END_S - SLICE_START_S) / OSD_WINDOW_SECONDS));
    console.log(
      `  ${strict.length} half-second windows, ${strict.filter((r) => r.truth).length} strictly co-active; ` +
        `${led.length} speaker-led 1.5 s windows, ${led.filter((r) => r.truth).length} with a real cut-in; ` +
        `${passes} model passes, ${(passMs / passes).toFixed(1)} ms each (onnxruntime-node, this machine)`,
    );
    expect(led.filter((r) => r.truth).length).toBeGreaterThan(20);
  });

  it("A. on the heuristic's own windows and truth: is the signal there?", () => {
    console.log("  threshold  called  precision  recall     (heuristic at its shipped rule: 64% / 9%; base rate below)");
    for (const thr of THRESHOLDS) {
      const r = prf(led, thr);
      console.log(`  ${thr.toFixed(3)}     ${String(r.called).padStart(5)}     ${(r.precision * 100).toFixed(0).padStart(4)}%    ${(r.recall * 100).toFixed(0).padStart(4)}%`);
    }
    const at = prf(led, OSD_THRESHOLD);
    console.log(`  base rate ${(at.base * 100).toFixed(1)}%`);
    expect(at.precision).toBeGreaterThan(at.base); // better than a coin; how much better is the printed table
  });

  it("A. the LADDER on the same truth (sustained >= 2 s), against the 80% bar; reported, decides nothing here", () => {
    console.log("  threshold  runs>=2s  right  precision   (heuristic's best: 56%)");
    let best = { thr: 0, runs: 0, precision: 0 };
    for (const thr of THRESHOLDS) {
      const l = ladder(led, thr, 4, 0.5);
      console.log(`  ${thr.toFixed(3)}      ${String(l.runs).padStart(4)}    ${String(l.right).padStart(4)}     ${(l.precision * 100).toFixed(0).padStart(4)}%`);
      if (l.runs >= 5 && l.precision > best.precision) best = { thr, runs: l.runs, precision: l.precision };
    }
    console.log(
      best.precision >= SHIP_BAR
        ? `  -> on THIS meeting the ladder clears ${SHIP_BAR * 100}% (threshold ${best.thr}, ${best.runs} runs). Held-out recordings do not (69%), so it stays a tag.`
        : `  -> best ${(best.precision * 100).toFixed(0)}% at threshold ${best.thr} (${best.runs} runs); bar is ${SHIP_BAR * 100}%. Stays a Developer-mode tag.`,
    );
    expect(best.runs).toBeGreaterThan(0);
  });

  it("B. strict co-activity truth: reported so nobody mistakes the tag for 'both mouths open at once'", () => {
    console.log("  threshold  called  precision  recall   runs>=2s right");
    for (const thr of THRESHOLDS) {
      const r = prf(strict, thr);
      const l = ladder(strict, thr, 4, OSD_WINDOW_SECONDS);
      console.log(
        `  ${thr.toFixed(3)}     ${String(r.called).padStart(5)}     ${(r.precision * 100).toFixed(0).padStart(4)}%    ${(r.recall * 100).toFixed(0).padStart(4)}%      ${String(l.runs).padStart(3)}  ${String(l.right).padStart(3)}`,
      );
    }
    const at = prf(strict, OSD_THRESHOLD);
    console.log(`  base rate ${(at.base * 100).toFixed(1)}%`);
    expect(at.precision).toBeGreaterThan(2 * at.base);
    expect(at.recall).toBeGreaterThan(0.5);
  });

  it("the turn-level probe reads a real 20 s stretch end to end", async () => {
    const session = await nodeOrtSessionFactory()(MODEL);
    const seg = new PyannoteOverlapSegmenter(session);
    const mix = readCorpusWavTo16k(MIX);
    const a = Math.round(300 * OSD_SAMPLE_RATE);
    const b = Math.round(320 * OSD_SAMPLE_RATE);
    const s = await probeOverlapWithSegmenter(mix.subarray(a, b), OSD_SAMPLE_RATE, seg);
    await seg.release();
    expect(s).not.toBeNull();
    expect(s!.windows).toBe(40);
    expect(s!.longestMixedRunSeconds).toBeLessThanOrEqual(s!.mixedSeconds);
  }, 120_000);
});

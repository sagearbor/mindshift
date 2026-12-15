/**
 * On-device speaker identity for the fast loop.
 *
 * Vector math (`l2Normalize` / `cosine` / `runningMeanEmbedding`) and the
 * unknown-speaker clustering (`assignSpeakers`) are ports of server/speaker_id.py
 * and server/watch/diarize.py::assign_speakers, so a voiceprint enrolled on
 * the server matches on the phone with the same threshold (`MATCH_THRESHOLD`
 * 0.60) and the same clustering rule (`CLUSTER_THRESHOLD` 0.55).
 * `identifyClusters` is the port of speaker_id.identify_from_embeddings —
 * the absolute bar PLUS the cross-recording CONTRAST match (see the
 * `CROSS_MATCH_*` constants) with the same greedy one-to-one assignment.
 *
 * `SpeakerLabeler` is the session-scoped online form: every finalized turn's
 * embedding is matched greedily against the enrolled people (best cosine,
 * above threshold), else clustered against the "unknown" centroids seen so far
 * in THIS session. After every cluster update the whole set of running
 * centroids is re-identified with `identifyClusters`, so a cluster can GAIN a
 * person once a second cluster exists to contrast against, and can LOSE it to
 * a later cluster that beats it by the margin (a person is one voice). The
 * raw "Speaker A/B" label stays the wire key either way; the identity rides
 * along on `personId` / `isSelf` / `basis`. Honesty rules carried over from
 * the server:
 *
 * - no enrolled self-voiceprint => `isSelf` is `null`, never a guess;
 * - a turn that couldn't be embedded gets no identity (speaker "Unknown").
 *
 * Embeddings come from the ECAPA ONNX export (Foundation B's
 * scripts/export_ecapa_onnx.py: f32 [1, T] @ 16 kHz -> 192-d L2-normalized)
 * through the `OnnxSession` seam; `EcapaEmbedder` is that adapter.
 */
import type { OnnxSession } from "./ort";
import { float32Tensor } from "./ort";

export const MATCH_THRESHOLD = 0.60;
/**
 * The bar a cluster must clear against a person's RAISED print
 * (`EnrolledPerson.raisedEmbedding`). Higher than [MATCH_THRESHOLD] on
 * purpose, and this is the least obvious number in the file: shouting
 * COMPRESSES individual differences — everyone's raised voice is more alike
 * than everyone's calm voice — so a raised print is a LESS discriminative
 * print and cannot reuse the calm bar. Measured over 24 speakers
 * (`__tests__/speakerShoutIdentity.test.ts`): at 0.65 the raised print
 * recognises every speaker's own shout but also accepts 6 of 552 strangers';
 * at 0.74 it still recognises 24/24 and accepts NONE. 0.74 is the lowest bar
 * that is clean, and 0.76/0.78/0.80 are equally clean, so there is headroom
 * above it rather than a cliff.
 */
export const RAISED_MATCH_THRESHOLD = 0.74;
/**
 * Cross-recording ("contrast") match — ports of server/speaker_id.py's
 * CROSS_MATCH_* (read the calibration note there). The same person scores
 * only 0.24-0.45 against a print from ANOTHER room/mic (the owner's real
 * print: restaurant 0.76 absolute, family 0.73, poker night 0.42), so the
 * 0.65 bar alone never called the owner "self" in a real live session.
 * A cluster is accepted as person P below the bar when ALL of: cosine >=
 * `CROSS_MATCH_THRESHOLD`; P's print pools >= `CROSS_MATCH_MIN_SETTINGS`
 * distinct recordings (`EnrolledPerson.settings`); at least two clusters
 * exist to contrast; and this cluster beats every OTHER cluster's score for
 * P by >= `CROSS_MATCH_MARGIN` (measured owner-vs-runner-up gaps 0.16-0.63;
 * non-owners <= 0.19). Every match records its `basis` so a contrast "You"
 * is never mistaken for a 0.65 one.
 */
export const CROSS_MATCH_THRESHOLD = 0.4;
export const CROSS_MATCH_MARGIN = 0.15;
export const CROSS_MATCH_MIN_SETTINGS = 2;

/** How a (cluster, person) pair cleared the bar — server `match_basis`. */
/** "solo" is the journal's rule only: a lone voice (no second cluster yet)
 *  at >= CROSS_MATCH_THRESHOLD against a >= 2-recording self print —
 *  contrast can't run without a second voice, and a stranger measured
 *  <= 0.28 across settings. Never used for live coaching verdicts. */
/** "session" is the labeler's in-session adaptation (`SpeakerLabelerOptions`
 *  `sessionAdapt` / `sticky`): the owner accepted because THIS session already
 *  proved the enrolled print. Not a server basis — sent as null on the wire. */
export type MatchBasis = "absolute" | "raised" | "contrast" | "solo" | "session";
// Merge threshold for the ONLINE (live, on-device) unknown-speaker clustering.
// LOWER than the server/batch value (server/watch/diarize.py keeps 0.55) on
// purpose: live turns are short and the on-device ECAPA embedding of the SAME
// voice only reaches cosine ~0.43 @ 1.5 s / ~0.54 @ 2.0 s against the running
// centroid (the p10 numbers documented below), while a DIFFERENT voice stays
// < 0.31 in the clean two-party case. At 0.55 the same person kept scoring
// below threshold and founding fresh clusters — a real 2-voice therapist
// session split into 5 speakers (dx-45DS-H9DP, Pixel 10, 2026-08-26); the
// scene_couple_escalation fixture split 2 voices into 3.
//
// 0.48 is the tuned compromise, validated on the fixture pack: it merges the
// couple's stray fragment (2 speakers, 12/13 attribution, was 3/11) and drops
// a family_real cluster, WHILE keeping poker6's six distinct voices as six and
// leaving the 3-party family scene unchanged. The one cost is scene_meeting4
// (a 4-party business meeting, not the couples/family product core), whose
// speakers sit unusually close (0.48-0.55) and lose some separation
// (14->11/17). Batch diarization runs on longer, cleaner segments and keeps
// 0.55. Lower this further only with fresh fixture evidence (harness rule:
// investigate a regression, don't just lower).
export const CLUSTER_THRESHOLD = 0.48;
export const ECAPA_DIM = 192;
/**
 * Below this much audio an ECAPA embedding is too unstable to FOUND a new
 * unknown-speaker cluster on. Measured with the replay harness (cosine of a
 * sliding window of the self voice against a print pooled from another
 * scene): p10 0.14 @ 0.6 s, 0.29 @ 1.0 s, 0.43 @ 1.5 s, 0.54 @ 2.0 s, while
 * every other voice stayed < 0.31 at any length. Before this guard the
 * live loop minted a fresh "Speaker X" for nearly every sub-1.5 s fragment
 * (13 clusters for 2 voices on scene_couple_escalation). A short segment may
 * still MATCH an enrolled person or an existing cluster — it just never
 * spawns one; unmatched it is "Unknown" with `isSelf: null`.
 */
export const MIN_CLUSTER_SECONDS = 1.5;

/** The wearer rule's judge floor (2026-11-05): turns shorter than this are not judged
 *  (opt in with minJudgeSeconds; OFF by default - it costs replay.nudgeReport a pinned
 *  scene_meeting4 hit, see docs/research/2026-11-05-wearer-identity-rule.md). */
export const MIN_JUDGE_SECONDS = 1.5;

export interface EnrolledPerson {
  personId: string;
  displayName: string;
  isSelf: boolean;
  /** L2-normalized (or raw — cosine normalizes defensively) voiceprint of the
   *  person's ORDINARY speaking voice. This is what enrollment captures. */
  embedding: ArrayLike<number>;
  /**
   * The same person's RAISED voice, as a second prototype — or null/absent,
   * which is the normal state for anyone enrolled before 2026-09-07 and for
   * anyone whose enrollment audio held no clearly-louder passage.
   *
   * Why a person needs two prints rather than one averaged one, measured over
   * 24 speakers in `__tests__/speakerShoutIdentity.test.ts`: shouting moves the
   * embedding about as far as changing speaker does. A person's own shout sits
   * a median 0.393 from their calm print while a STRANGER's shout reaches
   * 0.375 against it, so the two distributions overlap and no single threshold
   * separates them — the best operating point recognises 46% of your own
   * shouts while misattributing 20% of other people's. Averaging the two modes
   * into one print is worse still: the midpoint matches neither, which is why
   * "keep adding to the print over time" cannot converge. Kept as a separate
   * prototype and matched at [RAISED_MATCH_THRESHOLD], the same 24 speakers
   * give 24/24 own shouts and 0 of 552 impostors.
   */
  raisedEmbedding?: ArrayLike<number> | null;
  /** "<source>@<revision>" the server embedded this print with (its
   *  `model` field); null/absent for a legacy profile. speakerIdSetup.ts
   *  refuses to match a print against a model of a different revision. */
  model?: string | null;
  /** Server-reported length of `embedding`, when known. */
  dim?: number | null;
  /** Distinct recordings pooled into the print (server `settings`); absent
   *  / 0 counts as ONE, which keeps the contrast match off for that person
   *  (a single-recording print is exactly the case it must not trust). */
  settings?: number | null;
}

/** Where enrolled voiceprints come from. Production: GET from the server
 *  (Foundation B's people list); tests: a fixture. */
export interface VoiceprintStore {
  list(): Promise<EnrolledPerson[]>;
}

export class StaticVoiceprintStore implements VoiceprintStore {
  constructor(private readonly people: EnrolledPerson[]) {}
  async list() {
    return this.people;
  }
}

export function l2Normalize(vec: ArrayLike<number>): Float32Array {
  const out = Float32Array.from(vec as ArrayLike<number>);
  let norm = 0;
  for (let i = 0; i < out.length; i++) norm += out[i] * out[i];
  norm = Math.sqrt(norm);
  if (norm === 0) return out;
  for (let i = 0; i < out.length; i++) out[i] /= norm;
  return out;
}

/** Cosine similarity in [-1, 1]; 0 for a shape mismatch or empty input. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const na = l2Normalize(a);
  const nb = l2Normalize(b);
  if (na.length !== nb.length || na.length === 0) return 0;
  let dot = 0;
  for (let i = 0; i < na.length; i++) dot += na[i] * nb[i];
  return dot;
}

/** Fold `next` into a count-weighted running mean, renormalized. */
export function runningMeanEmbedding(
  existing: ArrayLike<number> | null,
  existingCount: number,
  next: ArrayLike<number>,
): Float32Array {
  const n = l2Normalize(next);
  if (existing === null || existingCount <= 0) return n;
  const blended = new Float32Array(n.length);
  for (let i = 0; i < n.length; i++) {
    blended[i] = (existing[i] * existingCount + n[i]) / (existingCount + 1);
  }
  return l2Normalize(blended);
}

export interface ClusterIdentity {
  personId: string;
  basis: MatchBasis;
  /** Cosine of the cluster centroid against the person's print. */
  score: number;
}

export interface IdentifyOptions {
  matchThreshold?: number;
  /** Bar against a person's RAISED print; see [RAISED_MATCH_THRESHOLD]. */
  raisedMatchThreshold?: number;
  crossMatchThreshold?: number;
  crossMatchMargin?: number;
  crossMatchMinSettings?: number;
}

/** Cosine rounded the way the server reports it (`round(x, 4)`), so the
 *  margin/floor comparisons land on the same side on both ends. */
function scoreOf(a: ArrayLike<number>, b: ArrayLike<number>): number {
  return Math.round(cosine(a, b) * 1e4) / 1e4;
}

/**
 * Pure port of speaker_id.identify_from_embeddings over already-computed
 * cluster embeddings: which cluster is which enrolled person, and why.
 *
 * Three ways a (cluster, person) pair clears the bar — ABSOLUTE (cosine >=
 * `MATCH_THRESHOLD` against the person's ordinary print), RAISED (>=
 * `RAISED_MATCH_THRESHOLD` against their raised print, when they have one),
 * or CONTRAST (the four conditions on `CROSS_MATCH_*` above). Assignment is
 * greedy one-to-one, highest score first: each cluster gets at most one
 * person, and each person wins at most one cluster PER PROTOTYPE.
 *
 * That last clause is the 2026-09-07 change and the whole point of the raised
 * print. Strict one-to-one meant a person's calm cluster took them and their
 * shouted cluster could then never be them, however well it scored — so the
 * loudest moment in a conversation, the one most worth nudging, was silently
 * filed under a stranger. A voice that splits into a calm cluster and a raised
 * cluster is one person speaking two ways, and it is now allowed to be. Each
 * prototype still wins at most one cluster, so a person can never absorb an
 * unbounded number of them.
 *
 * Ties break deterministically (cluster label, then person id). Below every
 * bar => absent from the result. Parity is pinned by
 * __tests__/fixtures/speakerCrossMatch.json, generated from the Python.
 */
export function identifyClusters(
  clusterEmbeddings: ReadonlyMap<string, ArrayLike<number>>,
  people: readonly EnrolledPerson[],
  opts: IdentifyOptions = {},
): Map<string, ClusterIdentity> {
  const threshold = opts.matchThreshold ?? MATCH_THRESHOLD;
  const crossThreshold = opts.crossMatchThreshold ?? CROSS_MATCH_THRESHOLD;
  const margin = opts.crossMatchMargin ?? CROSS_MATCH_MARGIN;
  const minSettings = opts.crossMatchMinSettings ?? CROSS_MATCH_MIN_SETTINGS;
  const raisedThreshold = opts.raisedMatchThreshold ?? RAISED_MATCH_THRESHOLD;
  const prints = people.map((person) => ({
    person,
    vec: l2Normalize(person.embedding),
    raised: person.raisedEmbedding ? l2Normalize(person.raisedEmbedding) : null,
  }));
  const labels = Array.from(clusterEmbeddings.keys());
  // scores[label][personId] — always the ORDINARY print. The contrast rule's
  // margin arithmetic is defined on it, and mixing a raised score into that
  // comparison would compare two different questions.
  const scores = new Map<string, Map<string, number>>();
  const raisedScores = new Map<string, Map<string, number>>();
  for (const label of labels) {
    const emb = clusterEmbeddings.get(label) as ArrayLike<number>;
    const row = new Map<string, number>();
    const raisedRow = new Map<string, number>();
    for (const { person, vec, raised } of prints) {
      row.set(person.personId, scoreOf(emb, vec));
      if (raised) raisedRow.set(person.personId, scoreOf(emb, raised));
    }
    scores.set(label, row);
    raisedScores.set(label, raisedRow);
  }
  // `prototype` is what the person spends on this cluster: "calm" or "raised".
  // Each is spendable once, which is what replaces strict one-to-one.
  const candidates: { score: number; label: string; personId: string; basis: MatchBasis; prototype: string }[] = [];
  for (const label of labels) {
    const row = scores.get(label) as Map<string, number>;
    const raisedRow = raisedScores.get(label) as Map<string, number>;
    for (const { person } of prints) {
      const pid = person.personId;
      const score = row.get(pid) as number;
      const raisedScore = raisedRow.get(pid);
      if (score >= threshold) {
        candidates.push({ score, label, personId: pid, basis: "absolute", prototype: "calm" });
        continue;
      }
      // The same voice, raised. Only when the person actually has a raised
      // print — nobody gets one by default, so this can never loosen matching
      // for an existing profile.
      if (raisedScore !== undefined && raisedScore >= raisedThreshold) {
        candidates.push({ score: raisedScore, label, personId: pid, basis: "raised", prototype: "raised" });
        continue;
      }
      if (score < crossThreshold || labels.length < 2) continue;
      const settings = Math.trunc(person.settings || 0) || 1;
      if (settings < minSettings) continue;
      let runnerUp = -Infinity;
      for (const other of labels) {
        if (other === label) continue;
        runnerUp = Math.max(runnerUp, (scores.get(other) as Map<string, number>).get(pid) as number);
      }
      if (score - runnerUp >= margin) {
        candidates.push({ score, label, personId: pid, basis: "contrast", prototype: "calm" });
      }
    }
  }
  candidates.sort((a, b) => {
    if (a.score !== b.score) return b.score - a.score;
    if (a.label !== b.label) return a.label < b.label ? -1 : 1;
    if (a.personId !== b.personId) return a.personId < b.personId ? -1 : 1;
    return 0;
  });
  const matched = new Map<string, ClusterIdentity>();
  // Keyed by person AND prototype: "p1|calm" and "p1|raised" are separate
  // spends, so one voice may claim its calm cluster and its shouted one — and
  // no more than that.
  const takenPrototypes = new Set<string>();
  for (const c of candidates) {
    const key = `${c.personId}|${c.prototype}`;
    if (matched.has(c.label) || takenPrototypes.has(key)) continue;
    matched.set(c.label, { personId: c.personId, basis: c.basis, score: c.score });
    takenPrototypes.add(key);
  }
  return matched;
}

/**
 * Batch port of diarize.py::assign_speakers — labels "self" | "other-N" |
 * null. Kept verbatim (single self-print) so the golden behaviour is
 * testable against the Python; `SpeakerLabeler` generalizes it to many
 * enrolled people.
 */
export function assignSpeakers(
  embeddings: (ArrayLike<number> | null)[],
  selfPrint: ArrayLike<number> | null,
  selfThreshold = MATCH_THRESHOLD,
  clusterThreshold = CLUSTER_THRESHOLD,
): (string | null)[] {
  const selfVec = selfPrint ? l2Normalize(selfPrint) : null;
  const centroids: Float32Array[] = [];
  const counts: number[] = [];
  const labels: (string | null)[] = [];
  for (const emb of embeddings) {
    if (emb === null) {
      labels.push(null);
      continue;
    }
    if (selfVec && cosine(emb, selfVec) >= selfThreshold) {
      labels.push("self");
      continue;
    }
    let bestIdx: number | null = null;
    let bestScore = -1;
    centroids.forEach((c, idx) => {
      const score = cosine(emb, c);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    });
    if (bestIdx !== null && bestScore >= clusterThreshold) {
      const i: number = bestIdx;
      centroids[i] = runningMeanEmbedding(centroids[i], counts[i], emb);
      counts[i] += 1;
      labels.push(`other-${i + 1}`);
    } else {
      centroids.push(l2Normalize(emb));
      counts.push(1);
      labels.push(`other-${centroids.length}`);
    }
  }
  return labels;
}

export interface SpeakerVerdict {
  /** Display label: enrolled display name, or "Speaker A/B/…" for an unknown
   *  cluster (the app's existing convention), or "Unknown" with no embedding. */
  speaker: string;
  personId: string | null;
  displayName: string | null;
  /** true/false when decidable; null when nobody is enrolled as self or the
   *  turn had no embedding — the TurnLocalEvent.is_self contract. */
  isSelf: boolean | null;
  /** Cosine that produced the match / cluster join; null when unmatched. */
  score: number | null;
  /** WHY the turn carries a person: "absolute" (>= MATCH_THRESHOLD) or
   *  "contrast" (the in-session cross-recording rule); null for an
   *  unidentified cluster or a mid-call binding. */
  basis: MatchBasis | null;
  /** Cosine of this turn against the owner's print (null without a self
   *  print or embedding) — reported even when it did NOT match, so a caller
   *  with a looser context (the journal's solo rule) can decide. */
  selfScore?: number | null;
}

/** A cluster's current person, as the labeler resolves it (raw label keyed). */
export interface ClusterAssignment extends ClusterIdentity {
  displayName: string;
  isSelf: boolean;
}

const NO_IDENTITY: SpeakerVerdict = Object.freeze({
  speaker: "Unknown",
  personId: null,
  displayName: null,
  isSelf: null,
  score: null,
  basis: null,
});

/** "Speaker A", "Speaker B", … for unknown cluster index 0, 1, … */
export function unknownLabel(index: number): string {
  return `Speaker ${String.fromCharCode(65 + (index % 26))}`;
}

/**
 * Tuning knobs for [SpeakerLabeler]. Every field defaults to the shipped
 * behaviour, so `{}` is exactly the labeler as it was. JSON-safe on purpose:
 * the replay harness passes it through `recordingReplay.ts --speaker-opts`.
 */
export interface SpeakerLabelerOptions {
  matchThreshold?: number;
  clusterThreshold?: number;
  minClusterSeconds?: number;
  raisedMatchThreshold?: number;
  /**
   * In-session adaptation of the OWNER's print. The enrolled print comes from
   * another room / mic / day; the same voice in THIS session scores lower
   * against it than against itself. Turns that clear `minScore` against the
   * enrolled print (and last >= `minSeconds`) are pooled into a session print;
   * once `minTurns` are pooled, a later turn is the owner (basis "session")
   * when it scores >= `matchThreshold` against the session print AND still
   * >= `printFloor` against the enrolled one. Drift guard: only turns the
   * ENROLLED print vouched for are ever pooled — a session-matched turn is
   * never folded back in, so the session print cannot walk away by
   * reinforcing itself, and the floor keeps it tied to the enrolled voice.
   */
  sessionAdapt?: {
    minScore: number;
    minSeconds: number;
    minTurns: number;
    matchThreshold: number;
    printFloor: number;
    /**
     * Relative session match (2026-12-15, OFF unless set): the turn must also
     * be closer to the session print than to ANY other voice cluster heard this
     * session, by at least this cosine margin. A room colours every voice, so
     * "close to the session print" alone also admits other people; with no
     * other cluster yet there is nothing to beat and the match stands.
     * Measured (docs/research/2026-12-15-wearer-identity-cluster-rules.md):
     * not a win on the corpus bench, kept as an opt-in for real-phone replays.
     */
    otherMargin?: number;
  } | null;
  /** After `after` enrolled-print matches of the owner this session, the
   *  owner's bar against the enrolled print relaxes to `threshold` (basis
   *  "session"): the print has proven itself in this room. */
  sticky?: { after: number; threshold: number } | null;
  /** A turn shorter than this that is NOT matched to the owner gets
   *  `isSelf: null` (undecided) instead of `false`: a sub-second embedding
   *  is not evidence that someone else spoke. */
  shortUndecidedSeconds?: number;
  /**
   * Sub-turn ECAPA windows. The loop cuts a long turn into non-overlapping
   * `seconds` windows (at most `maxWindows`, newest audio) and embeds each;
   * the labeler scores every window against the owner's print. A window
   * >= `selfThreshold` is an owner window, one < `otherCeiling` is clearly
   * someone else. Then:
   * - the full turn missed the owner but >= `minFrac` of windows are owner
   *   windows -> the owner (basis absolute: windows matched the print);
   * - some, but fewer than `minFrac`, owner windows -> undecided (a mixed /
   *   overlapped turn is not evidence that someone else spoke);
   * - the full turn matched the owner but most windows are clearly someone
   *   else -> undecided (overlap carried the match).
   */
  windowVote?: {
    seconds: number;
    selfThreshold: number;
    otherCeiling: number;
    minFrac: number;
    maxWindows: number;
    /** Overlap exclusion: when set, a full-turn owner match is dropped to
     *  undecided as soon as this fraction of the windows is clearly someone
     *  else, however many owner windows there are (the wearer talking over
     *  another voice is not a clean turn). Unset = the older rule (veto only
     *  when most windows are someone else AND owner windows are scarce). */
    vetoOtherFrac?: number;
  } | null;
  /**
   * Wearer decision rule (2026-11-05): a turn shorter than this is not judged
   * at all - no match, no cluster, no is_self claim either way (a sub-1.5 s
   * embedding is not evidence of who spoke). Default 0 (OFF): at 1.5 s the
   * replay.nudgeReport gate loses a pinned scene_meeting4 hit, and on DEV it
   * changed no recall / false-self number. A short owner MATCH still counts.
   * Callers that pass no `seconds` are never guarded.
   */
  minJudgeSeconds?: number;
  /**
   * Seconds-weighted wearer estimate per unknown cluster. Every judged turn
   * that lands in a cluster adds its duration and (duration x cosine to the
   * owner's print). Once the cluster holds >= `minSeconds` of audio over
   * >= `minTurns` turns and the seconds-weighted mean cosine is
   * >= `meanScore`, the cluster IS the owner (basis "session"). One long
   * consistent stretch beats many fragments; an abstained or overlapped
   * turn adds nothing. Null/absent = off.
   */
  clusterSelfVote?: { minSeconds: number; meanScore: number; minTurns?: number } | null;
}

export class SpeakerLabeler {
  private readonly people: { person: EnrolledPerson; vec: Float32Array }[];
  private hasSelf: boolean;
  private centroids: Float32Array[] = [];
  private counts: number[] = [];
  /** cluster index -> current identity (identifyClusters over all centroids). */
  private identities: Map<number, ClusterIdentity> = new Map();
  /** Bumps whenever `identities` changes — a cheap "did anything move" check. */
  private revision = 0;
  private readonly matchThreshold: number;
  private readonly clusterThreshold: number;
  private readonly minClusterSeconds: number;
  private readonly raisedMatchThreshold: number;
  private readonly sessionAdapt: SpeakerLabelerOptions["sessionAdapt"];
  private readonly sticky: SpeakerLabelerOptions["sticky"];
  private readonly shortUndecidedSeconds: number;
  private readonly windowVote: SpeakerLabelerOptions["windowVote"];
  private readonly minJudgeSeconds: number;
  private readonly clusterSelfVote: SpeakerLabelerOptions["clusterSelfVote"];
  /** cluster index -> {seconds, seconds x selfScore, turns} for clusterSelfVote. */
  private clusterEvidence: Map<number, { sec: number; weighted: number; turns: number }> = new Map();
  /** Running mean of the owner's print-vouched turns this session. */
  private sessionSelf: Float32Array | null = null;
  private sessionSelfCount = 0;
  /** Owner matches against the ENROLLED print this session (sticky). */
  private selfPrintMatches = 0;

  /** `opts` is either the tuning object or, for older callers, the match
   *  threshold followed by the cluster threshold and the minimum seconds. */
  constructor(
    people: EnrolledPerson[],
    opts: SpeakerLabelerOptions | number = {},
    clusterThreshold?: number,
    minClusterSeconds?: number,
  ) {
    const o: SpeakerLabelerOptions =
      typeof opts === "number" ? { matchThreshold: opts, clusterThreshold, minClusterSeconds } : opts;
    this.matchThreshold = o.matchThreshold ?? MATCH_THRESHOLD;
    this.clusterThreshold = o.clusterThreshold ?? CLUSTER_THRESHOLD;
    this.minClusterSeconds = o.minClusterSeconds ?? MIN_CLUSTER_SECONDS;
    this.raisedMatchThreshold = o.raisedMatchThreshold ?? RAISED_MATCH_THRESHOLD;
    this.sessionAdapt = o.sessionAdapt ?? null;
    this.sticky = o.sticky ?? null;
    this.shortUndecidedSeconds = o.shortUndecidedSeconds ?? 0;
    this.windowVote = o.windowVote ?? null;
    this.minJudgeSeconds = o.minJudgeSeconds ?? 0;
    this.clusterSelfVote = o.clusterSelfVote ?? null;
    this.people = people.map((person) => ({
      person,
      vec: l2Normalize(person.embedding),
    }));
    this.hasSelf = people.some((p) => p.isSelf);
  }

  get enrolledCount() {
    return this.people.length;
  }

  /** Whether anyone enrolled is the owner — the basis for `isSelf: false`. */
  get hasSelfPrint(): boolean {
    return this.hasSelf;
  }

  /** Increments each time a cluster gains, loses or changes its person. */
  get identityRevision(): number {
    return this.revision;
  }

  /** Recordings pooled into the owner's print (`settings`); 0 without one. */
  get selfSettings(): number {
    const self = this.people.find((p) => p.person.isSelf);
    return self ? Math.trunc(self.person.settings || 0) || 1 : 0;
  }

  /** Running unknown-voice clusters this session. */
  get clusterCount(): number {
    return this.centroids.length;
  }

  /** Every identified cluster, keyed by its raw "Speaker X" label. */
  clusterAssignments(): Map<string, ClusterAssignment> {
    const out = new Map<string, ClusterAssignment>();
    for (const [idx, id] of this.identities) {
      const person = this.personById(id.personId);
      if (!person) continue;
      out.set(unknownLabel(idx), { ...id, displayName: person.displayName, isSelf: person.isSelf });
    }
    return out;
  }

  private personById(personId: string): EnrolledPerson | null {
    return this.people.find((p) => p.person.personId === personId)?.person ?? null;
  }

  /** Re-run the one-to-one identification over ALL current centroids. */
  private reidentify(): void {
    const clusters = new Map<string, Float32Array>();
    this.centroids.forEach((c, i) => clusters.set(String(i), c));
    const next = new Map<number, ClusterIdentity>();
    for (const [key, id] of identifyClusters(clusters, this.people.map((p) => p.person), {
      matchThreshold: this.matchThreshold,
      raisedMatchThreshold: this.raisedMatchThreshold,
    })) {
      next.set(Number(key), id);
    }
    let changed = next.size !== this.identities.size;
    if (!changed) {
      for (const [idx, id] of next) {
        const prev = this.identities.get(idx);
        if (!prev || prev.personId !== id.personId || prev.basis !== id.basis) {
          changed = true;
          break;
        }
      }
    }
    this.identities = next;
    if (changed) this.revision += 1;
  }

  /**
   * Add (or replace, by personId) an enrolled person MID-SESSION — the
   * mid-call "that's Mom" flow learns a voice from the session's own pooled
   * audio and hands the print here so later turns match by voiceprint, not
   * just by cluster. `isSelf` on the new person makes unmatched clusters
   * honestly "not self" from now on, exactly as a pre-enrolled self would.
   */
  addPerson(person: EnrolledPerson): void {
    const idx = this.people.findIndex((p) => p.person.personId === person.personId);
    const entry = { person, vec: l2Normalize(person.embedding) };
    if (idx >= 0) this.people[idx] = entry;
    else this.people.push(entry);
    if (person.isSelf) this.hasSelf = true;
    this.reidentify();
  }

  /** `seconds` is the segment's audio length; omit it to disable the
   *  short-segment guard (batch callers with known-good segments). */
  /** Read-only scores for the overlap probe (live/overlapProbe.ts): cosine
   *  vs the user's print, and the best cosine vs any OTHER known voice
   *  (non-self enrolled prints + session clusters not identified as self).
   *  Never founds clusters, never moves identities. */
  scoreWindow(embedding: ArrayLike<number>): { self: number | null; otherMax: number | null } {
    let self: number | null = null;
    let otherMax: number | null = null;
    for (const { person, vec } of this.people) {
      const score = cosine(embedding, vec);
      if (person.isSelf) self = self === null ? score : Math.max(self, score);
      else otherMax = otherMax === null ? score : Math.max(otherMax, score);
    }
    this.centroids.forEach((c, idx) => {
      const id = this.identities.get(idx)?.personId;
      if (id !== undefined && this.people.some((p) => p.person.personId === id && p.person.isSelf)) return;
      const score = cosine(embedding, c);
      otherMax = otherMax === null ? score : Math.max(otherMax, score);
    });
    return { self, otherMax };
  }

  /** Window length the loop should cut for `windowVote` (0 = off). */
  get identityWindowSeconds(): number {
    return this.windowVote?.seconds ?? 0;
  }

  /** Most windows the loop should embed per turn (0 = off). */
  get identityMaxWindows(): number {
    return this.windowVote?.maxWindows ?? 0;
  }

  /** `windows`: sub-turn embeddings (see `windowVote`); ignored when off. */
  label(embedding: ArrayLike<number> | null, seconds?: number, windows?: readonly ArrayLike<number>[]): SpeakerVerdict {
    if (embedding === null || embedding.length === 0) return { ...NO_IDENTITY };
    if (seconds !== undefined && seconds < this.minJudgeSeconds) {
      // Too short to JUDGE: only a clear voiceprint hit counts (a shout is
      // short, and an absolute match has no clean-turn false accepts); a miss
      // is silence, not "someone else", and never founds or joins a cluster.
      return this.shortTurnVerdict(embedding);
    }
    const vote = this.voteWindows(windows);
    const v = this.labelFull(embedding, seconds, vote);
    // Overlap veto: the full turn says owner, the windows say mostly not.
    const veto = this.windowVote?.vetoOtherFrac;
    if (
      v.isSelf === true &&
      vote &&
      (veto !== undefined ? vote.otherFrac >= veto : vote.selfFrac < vote.minFrac && vote.otherFrac >= 0.5)
    ) {
      return { ...NO_IDENTITY, selfScore: v.selfScore ?? null };
    }
    return v;
  }

  private shortTurnVerdict(embedding: ArrayLike<number>): SpeakerVerdict {
    let best: { person: EnrolledPerson; score: number } | null = null;
    let selfScore: number | null = null;
    for (const { person, vec } of this.people) {
      const score = cosine(embedding, vec);
      if (person.isSelf) selfScore = score;
      if (best === null || score > best.score) best = { person, score };
    }
    if (best && best.score >= this.matchThreshold) {
      return {
        speaker: best.person.displayName,
        personId: best.person.personId,
        displayName: best.person.displayName,
        isSelf: best.person.isSelf,
        score: best.score,
        basis: "absolute",
        selfScore,
      };
    }
    return { ...NO_IDENTITY, selfScore };
  }

  private voteWindows(windows: readonly ArrayLike<number>[] | undefined): {
    selfFrac: number;
    otherFrac: number;
    minFrac: number;
    best: number;
  } | null {
    const wv = this.windowVote;
    const self = this.people.find((p) => p.person.isSelf);
    if (!wv || !self || !windows || windows.length === 0) return null;
    const scores = windows.map((w) => cosine(w, self.vec));
    return {
      selfFrac: scores.filter((s) => s >= wv.selfThreshold).length / scores.length,
      otherFrac: scores.filter((s) => s < wv.otherCeiling).length / scores.length,
      minFrac: wv.minFrac,
      best: Math.max(...scores),
    };
  }

  private labelFull(
    embedding: ArrayLike<number>,
    seconds: number | undefined,
    vote: ReturnType<SpeakerLabeler["voteWindows"]>,
  ): SpeakerVerdict {
    // Greedy best-above-threshold against every enrolled print — the
    // ABSOLUTE path, unchanged: a turn that clears the 0.65 bar carries the
    // person outright and founds no cluster.
    let best: { person: EnrolledPerson; score: number } | null = null;
    let selfScore: number | null = null;
    for (const { person, vec } of this.people) {
      const score = cosine(embedding, vec);
      if (person.isSelf) selfScore = score;
      if (best === null || score > best.score) best = { person, score };
    }
    if (best && best.score >= this.matchThreshold) {
      if (best.person.isSelf) this.noteSelfPrintMatch(embedding, best.score, seconds);
      return {
        speaker: best.person.displayName,
        personId: best.person.personId,
        displayName: best.person.displayName,
        isSelf: best.person.isSelf,
        score: best.score,
        basis: "absolute",
        selfScore,
      };
    }
    const session = this.sessionSelfMatch(embedding, selfScore);
    if (session) return session;
    if (vote && vote.selfFrac >= vote.minFrac) {
      const self = this.people.find((p) => p.person.isSelf)?.person as EnrolledPerson;
      this.selfPrintMatches += 1; // counts toward sticky; never pooled (a mixed embedding)
      return {
        speaker: self.displayName,
        personId: self.personId,
        displayName: self.displayName,
        isSelf: true,
        score: vote.best,
        basis: "absolute",
        selfScore,
      };
    }
    if (vote && vote.selfFrac > 0) return { ...NO_IDENTITY, selfScore };
    const verdict = this.labelUnmatched(embedding, seconds, selfScore);
    if (verdict.isSelf === false && seconds !== undefined && seconds < this.shortUndecidedSeconds) {
      return { ...verdict, isSelf: null };
    }
    return verdict;
  }

  /** Session-print turns pooled so far (0 without `sessionAdapt`). */
  get sessionSelfTurns(): number {
    return this.sessionSelfCount;
  }

  private noteSelfPrintMatch(embedding: ArrayLike<number>, score: number, seconds: number | undefined): void {
    this.selfPrintMatches += 1;
    const a = this.sessionAdapt;
    if (!a || score < a.minScore || seconds === undefined || seconds < a.minSeconds) return;
    this.sessionSelf = runningMeanEmbedding(this.sessionSelf, this.sessionSelfCount, embedding);
    this.sessionSelfCount += 1;
  }

  /** The owner by in-session evidence (sticky / session print), or null. */
  private sessionSelfMatch(embedding: ArrayLike<number>, selfScore: number | null): SpeakerVerdict | null {
    if (selfScore === null) return null;
    const self = this.people.find((p) => p.person.isSelf)?.person;
    if (!self) return null;
    let score: number | null = null;
    if (this.sticky && this.selfPrintMatches >= this.sticky.after && selfScore >= this.sticky.threshold) {
      score = selfScore;
    }
    const a = this.sessionAdapt;
    if (score === null && a && this.sessionSelf && this.sessionSelfCount >= a.minTurns && selfScore >= a.printFloor) {
      const s = cosine(embedding, this.sessionSelf);
      if (s >= a.matchThreshold && this.beatsOtherVoices(embedding, s, a.otherMargin)) score = s;
    }
    if (score === null) return null;
    return {
      speaker: self.displayName,
      personId: self.personId,
      displayName: self.displayName,
      isSelf: true,
      score,
      basis: "session",
      selfScore,
    };
  }

  /** sessionAdapt.otherMargin: `score` (vs the session print) must beat the
   *  best cosine to any cluster not identified as the owner by `margin`. */
  private beatsOtherVoices(embedding: ArrayLike<number>, score: number, margin: number | undefined): boolean {
    if (margin === undefined) return true;
    let otherMax: number | null = null;
    this.centroids.forEach((c, idx) => {
      const id = this.identities.get(idx)?.personId;
      if (id !== undefined && this.personById(id)?.isSelf) return;
      const s = cosine(embedding, c);
      otherMax = otherMax === null ? s : Math.max(otherMax, s);
    });
    return otherMax === null || score - otherMax >= margin;
  }

  private labelUnmatched(embedding: ArrayLike<number>, seconds: number | undefined, selfScore: number | null): SpeakerVerdict {
    // Unknown: online clustering, order-stable, same as assign_speakers.
    let bestIdx: number | null = null;
    let bestScore = -1;
    this.centroids.forEach((c, idx) => {
      const score = cosine(embedding, c);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    });
    let idx: number;
    let score: number | null;
    if (bestIdx !== null && bestScore >= this.clusterThreshold) {
      idx = bestIdx;
      this.centroids[idx] = runningMeanEmbedding(this.centroids[idx], this.counts[idx], embedding);
      this.counts[idx] += 1;
      score = bestScore;
    } else if (seconds !== undefined && seconds < this.minClusterSeconds) {
      // Too short to be evidence of a NEW voice: no cluster, no identity,
      // and no claim about self either way.
      return { ...NO_IDENTITY, selfScore };
    } else {
      this.centroids.push(l2Normalize(embedding));
      this.counts.push(1);
      idx = this.centroids.length - 1;
      score = null;
    }
    // The centroid set changed: re-resolve who is who over ALL clusters (the
    // contrast rule needs every other cluster's score, and a person may move
    // to the cluster that now beats the rest by the margin).
    this.reidentify();
    const voted = this.clusterVote(idx, seconds, selfScore);
    if (voted) return voted;
    const identity = this.identities.get(idx) ?? null;
    const person = identity ? this.personById(identity.personId) : null;
    if (identity && person) {
      return {
        // The raw label stays the wire key: an inferred identity can be
        // revised, and the session record keeps one stable key per voice.
        speaker: unknownLabel(idx),
        personId: person.personId,
        displayName: person.displayName,
        isSelf: person.isSelf,
        score: identity.score,
        basis: identity.basis,
        selfScore,
      };
    }
    return {
      speaker: unknownLabel(idx),
      personId: null,
      displayName: null,
      // With an enrolled self we KNOW this isn't them (it didn't match);
      // without one there's no honest basis either way.
      isSelf: this.hasSelf ? false : null,
      score,
      basis: null,
      selfScore,
    };
  }

  /** clusterSelfVote: fold this judged turn into its cluster's evidence. */
  private clusterVote(idx: number, seconds: number | undefined, selfScore: number | null): SpeakerVerdict | null {
    const v = this.clusterSelfVote;
    const self = this.people.find((p) => p.person.isSelf)?.person;
    if (!v || !self || selfScore === null || seconds === undefined) return null;
    const ev = this.clusterEvidence.get(idx) ?? { sec: 0, weighted: 0, turns: 0 };
    ev.sec += seconds;
    ev.weighted += seconds * selfScore;
    ev.turns += 1;
    this.clusterEvidence.set(idx, ev);
    if (ev.sec < v.minSeconds || ev.turns < (v.minTurns ?? 2) || ev.weighted / ev.sec < v.meanScore) return null;
    return {
      speaker: unknownLabel(idx),
      personId: self.personId,
      displayName: self.displayName,
      isSelf: true,
      score: ev.weighted / ev.sec,
      basis: "session",
      selfScore,
    };
  }

  reset() {
    this.clusterEvidence = new Map();
    this.centroids = [];
    this.counts = [];
    this.identities = new Map();
    this.revision = 0;
    this.sessionSelf = null;
    this.sessionSelfCount = 0;
    this.selfPrintMatches = 0;
  }
}

/** Something that turns a turn's PCM into a voiceprint. */
export interface Embedder {
  embed(pcm: Float32Array, sampleRate: number): Promise<Float32Array>;
}

/** ECAPA ONNX export through the OnnxSession seam. */
export class EcapaEmbedder implements Embedder {
  constructor(private readonly session: OnnxSession) {}

  async embed(pcm: Float32Array, sampleRate: number): Promise<Float32Array> {
    if (sampleRate !== 16000) {
      throw new Error(`EcapaEmbedder: expected 16 kHz PCM, got ${sampleRate}`);
    }
    const inputName = this.session.inputNames[0];
    const out = await this.session.run({
      [inputName]: float32Tensor(pcm, [1, pcm.length]),
    });
    const first = out[this.session.outputNames[0]];
    if (!first) throw new Error("EcapaEmbedder: model returned no output");
    // Output may be [1, 192] or [1, 1, 192]; flatten and normalize — the
    // export already L2-normalizes, this is belt and braces.
    return l2Normalize(first.data as Float32Array);
  }
}

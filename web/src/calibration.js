/**
 * Personal calibration: a k-nearest-neighbour layer over samples you record.
 *
 * Samples are stored as raw landmarks in pixel space — the same thing
 * capture_gesture_dataset.py writes — so a recording session doubles as a
 * training set that train_gesture_model.py can consume via toJSONL().
 *
 * Feature vectors are derived once on load and cached in memory: k-NN needs
 * them every frame, and recomputing hundreds of them per frame would not keep
 * up with the camera.
 *
 * Landmarks are stored already scaled to pixels, so features are built with a
 * width/height of 1 — the extractor then passes the values through untouched,
 * exactly as the Python pipeline does with its pixel-space tuples.
 */

import { landmarksToFeatures } from "./features.js?v=37";
import { framesToSequenceFeatures } from "./sequence.js?v=37";

const STORAGE_KEY = "signal.calibration.v3";
/** v2 rows stored the detector's raw handedness, which is flipped (see fromTasksHandedness). */
const FLIPPED_HANDEDNESS_KEY = "signal.calibration.v2";
const CUSTOM_STORAGE_KEY = "signal.custom_phrases.v1";
const SEQ_STORAGE_KEY = "signal.sequence_clips.v1";
const LEGACY_KEYS = ["signal.calibration.v1"];
const CUSTOM_PREFIX = "CUSTOM_";
const PRECISION = 3;

/** Below this distance a recorded sample counts as "the same shape". */
const MATCH_DISTANCE = 1.45;
/** Neighbours consulted per prediction. */
const K = 5;
/** Fewer samples than this for a label and it is ignored — too noisy to trust. */
export const MIN_SAMPLES = 5;
/** Beyond this per label, extra samples add cost without accuracy. */
export const MAX_SAMPLES = 40;

const round = (v) => Number(v.toFixed(PRECISION));

export class Calibration {
  constructor() {
    /** @type {Map<string, {lm: number[][], h: string}[]>} */
    this.samples = new Map();
    /** @type {Map<string, string>} custom label -> display phrase */
    this.customPhrases = new Map();
    /** @type {Map<string, Float32Array[]>} derived, never persisted */
    this.features = new Map();
    /** @type {{labels: string[], mean: Float64Array, scale: Float64Array, W: Float64Array[], b: Float64Array, accuracy: number}|null} */
    this.neuralHead = null;
    this.#load();
  }

  #load() {
    try {
      // v1 stored feature vectors, which cannot be turned back into landmarks.
      for (const key of LEGACY_KEYS) localStorage.removeItem(key);

      const rawCustom = localStorage.getItem(CUSTOM_STORAGE_KEY);
      if (rawCustom) {
        for (const [label, text] of Object.entries(JSON.parse(rawCustom))) {
          if (typeof label === "string" && typeof text === "string" && text.trim()) {
            this.customPhrases.set(label, text.trim());
          }
        }
      }

      let raw = localStorage.getItem(STORAGE_KEY);
      const flipped = !raw && localStorage.getItem(FLIPPED_HANDEDNESS_KEY);
      if (flipped) raw = flipped;
      if (!raw) return;
      for (const [label, rows] of Object.entries(JSON.parse(raw))) {
        if (!Array.isArray(rows) || !rows.length) continue;
        const valid = rows.filter((r) => Array.isArray(r?.lm) && r.lm.length === 21);
        if (flipped) for (const row of valid) row.h = row.h === "Left" ? "Right" : "Left";
        if (valid.length) this.samples.set(label, valid);
      }
      if (flipped && this.#save()) localStorage.removeItem(FLIPPED_HANDEDNESS_KEY);
      for (const label of this.samples.keys()) this.#rebuild(label);
      this.#fitNeuralHead();
    } catch {
      /* Corrupt or blocked storage — start empty rather than break the app. */
    }
  }

  #rebuild(label) {
    const rows = this.samples.get(label) || [];
    this.features.set(
      label,
      rows.map((row) =>
        landmarksToFeatures(
          row.lm.map(([x, y, z]) => ({ x, y, z })),
          row.h,
          1,
          1,
        ),
      ),
    );
  }

  #save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(Object.fromEntries(this.samples)));
      return true;
    } catch {
      // Quota exceeded is realistic at 40 samples across many labels.
      return false;
    }
  }

  #saveCustomPhrases() {
    try {
      localStorage.setItem(
        CUSTOM_STORAGE_KEY,
        JSON.stringify(Object.fromEntries(this.customPhrases)),
      );
      return true;
    } catch {
      return false;
    }
  }

  isCustom(label) {
    return Boolean(label && this.customPhrases.has(label));
  }

  customLabels() {
    return [...this.customPhrases.keys()];
  }

  get displayNames() {
    return Object.fromEntries(this.customPhrases);
  }

  /**
   * Register a custom phrase shortcut (e.g. "Can you hear me?") and return
   * `{ label, text, created }`. Reuses an existing custom label if identical text exists.
   */
  createCustomPhrase(text) {
    const clean = String(text || "").trim().replace(/\s+/g, " ");
    if (!clean) return null;

    for (const [existingLabel, existingText] of this.customPhrases) {
      if (existingText.toLowerCase() === clean.toLowerCase()) {
        return { label: existingLabel, text: existingText, created: false };
      }
    }

    const baseSlug = clean
      .toUpperCase()
      .replace(/[^A-Z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 28) || "SHORTCUT";
    let label = `${CUSTOM_PREFIX}${baseSlug}`;
    let suffix = 2;
    while (this.customPhrases.has(label)) {
      label = `${CUSTOM_PREFIX}${baseSlug.slice(0, 24)}_${suffix}`;
      suffix += 1;
    }

    this.customPhrases.set(label, clean);
    this.#saveCustomPhrases();
    return { label, text: clean, created: true };
  }

  deleteCustomPhrase(label) {
    if (!label || !this.customPhrases.has(label)) return false;
    this.customPhrases.delete(label);
    this.samples.delete(label);
    this.features.delete(label);
    this.#fitNeuralHead();
    this.#saveCustomPhrases();
    this.#save();
    return true;
  }

  /**
   * @param {string} label
   * @param {{x:number,y:number,z:number}[]} pixels 21 landmarks in pixel space
   * @param {string} handedness as reported by the detector
   */
  add(label, pixels, handedness = "Right") {
    const rows = this.samples.get(label) || [];
    if (rows.length >= MAX_SAMPLES) rows.shift();
    rows.push({
      lm: pixels.map((p) => [round(p.x), round(p.y), round(p.z ?? 0)]),
      h: handedness === "Left" ? "Left" : "Right",
    });
    this.samples.set(label, rows);
    this.#rebuild(label);
    this.#fitNeuralHead();
    return this.#save();
  }

  get mode() {
    if (!this.isActive) return "empty";
    return this.neuralHead ? "softmax-nn" : "knn";
  }

  get neuralAccuracy() {
    return this.neuralHead ? this.neuralHead.accuracy : null;
  }

  /**
   * Fit a lightweight L2-regularized Softmax Neural Head over standardized
   * personal samples whenever >= 2 labels are active. Takes ~5-15ms in JS.
   */
  #fitNeuralHead() {
    const labels = this.trainedLabels;
    if (labels.length < 2) {
      this.neuralHead = null;
      return;
    }

    const X = [];
    const y = [];
    for (let c = 0; c < labels.length; c += 1) {
      for (const feat of this.features.get(labels[c]) || []) {
        X.push(feat);
        y.push(c);
      }
    }
    const N = X.length;
    const D = X[0].length;
    const C = labels.length;
    if (N < MIN_SAMPLES * 2) {
      this.neuralHead = null;
      return;
    }

    const mean = new Float64Array(D);
    for (let n = 0; n < N; n += 1) {
      const row = X[n];
      for (let d = 0; d < D; d += 1) mean[d] += row[d];
    }
    for (let d = 0; d < D; d += 1) mean[d] /= N;

    const scale = new Float64Array(D);
    for (let n = 0; n < N; n += 1) {
      const row = X[n];
      for (let d = 0; d < D; d += 1) {
        const diff = row[d] - mean[d];
        scale[d] += diff * diff;
      }
    }
    for (let d = 0; d < D; d += 1) {
      const std = Math.sqrt(scale[d] / N);
      scale[d] = std > 1e-4 ? std : 1.0;
    }

    const Xs = X.map((row) => {
      const z = new Float64Array(D);
      for (let d = 0; d < D; d += 1) z[d] = (row[d] - mean[d]) / scale[d];
      return z;
    });

    const W = Array.from({ length: C }, () => new Float64Array(D));
    const b = new Float64Array(C);
    const logits = new Float64Array(C);
    const probs = new Float64Array(C);

    const epochs = 70;
    const lr = 0.16;
    const reg = 0.004;

    for (let epoch = 0; epoch < epochs; epoch += 1) {
      const gW = Array.from({ length: C }, () => new Float64Array(D));
      const gb = new Float64Array(C);

      for (let n = 0; n < N; n += 1) {
        const xn = Xs[n];
        let maxL = -Infinity;
        for (let c = 0; c < C; c += 1) {
          let s = b[c];
          const wc = W[c];
          for (let d = 0; d < D; d += 1) s += wc[d] * xn[d];
          logits[c] = s;
          if (s > maxL) maxL = s;
        }
        let sumExp = 0;
        for (let c = 0; c < C; c += 1) {
          probs[c] = Math.exp(logits[c] - maxL);
          sumExp += probs[c];
        }
        for (let c = 0; c < C; c += 1) {
          const err = probs[c] / sumExp - (c === y[n] ? 1 : 0);
          gb[c] += err;
          const gwc = gW[c];
          for (let d = 0; d < D; d += 1) gwc[d] += err * xn[d];
        }
      }

      const stepLr = lr / (1 + epoch * 0.02);
      for (let c = 0; c < C; c += 1) {
        b[c] -= stepLr * (gb[c] / N);
        const wc = W[c];
        const gwc = gW[c];
        for (let d = 0; d < D; d += 1) {
          wc[d] -= stepLr * (gwc[d] / N + reg * wc[d]);
        }
      }
    }

    let correct = 0;
    for (let n = 0; n < N; n += 1) {
      const xn = Xs[n];
      let bestC = 0;
      let bestL = -Infinity;
      for (let c = 0; c < C; c += 1) {
        let s = b[c];
        const wc = W[c];
        for (let d = 0; d < D; d += 1) s += wc[d] * xn[d];
        if (s > bestL) {
          bestL = s;
          bestC = c;
        }
      }
      if (bestC === y[n]) correct += 1;
    }

    this.neuralHead = { labels, mean, scale, W, b, accuracy: correct / N };
  }

  #predictSoftmax(features) {
    const head = this.neuralHead;
    if (!head) return null;
    const { labels, mean, scale, W, b } = head;
    const C = labels.length;
    const D = features.length;
    const logits = new Float64Array(C);
    let maxL = -Infinity;
    for (let c = 0; c < C; c += 1) {
      let s = b[c];
      const wc = W[c];
      for (let d = 0; d < D; d += 1) {
        s += wc[d] * ((features[d] - mean[d]) / scale[d]);
      }
      logits[c] = s;
      if (s > maxL) maxL = s;
    }
    let sumExp = 0;
    let bestC = 0;
    for (let c = 0; c < C; c += 1) {
      logits[c] = Math.exp(logits[c] - maxL);
      sumExp += logits[c];
      if (logits[c] > logits[bestC]) bestC = c;
    }
    return { label: labels[bestC], confidence: logits[bestC] / sumExp };
  }

  countFor(label) {
    return this.samples.get(label)?.length || 0;
  }

  get counts() {
    return Object.fromEntries([...this.samples].map(([l, r]) => [l, r.length]));
  }

  /** Labels with enough samples to be used for matching. */
  get trainedLabels() {
    return [...this.samples]
      .filter(([, rows]) => rows.length >= MIN_SAMPLES)
      .map(([label]) => label);
  }

  get total() {
    let n = 0;
    for (const rows of this.samples.values()) n += rows.length;
    return n;
  }

  get isActive() {
    return this.trainedLabels.length > 0;
  }

  clear(label) {
    if (label) {
      this.samples.delete(label);
      this.features.delete(label);
    } else {
      this.samples.clear();
      this.features.clear();
    }
    this.#fitNeuralHead();
    this.#save();
  }

  /**
   * Nearest-neighbour match against recorded samples.
   * @param {Float32Array} features
   * @returns {{label: string, confidence: number, distance: number}|null}
   */
  predict(features) {
    if (!this.isActive) return null;

    /** @type {{label: string, d: number}[]} */
    const near = [];
    for (const [label, rows] of this.features) {
      if ((this.samples.get(label)?.length || 0) < MIN_SAMPLES) continue;
      for (const row of rows) {
        // Prune against whichever bound is tighter: the match cutoff, or the
        // worst neighbour currently held. Squared to avoid a sqrt per row.
        const worst = near.length === K ? near[K - 1].d : MATCH_DISTANCE;
        const limit = Math.min(worst, MATCH_DISTANCE) ** 2;

        let sum = 0;
        let pruned = false;
        for (let i = 0; i < row.length; i += 1) {
          const delta = features[i] - row[i];
          sum += delta * delta;
          if (sum > limit) {
            // Partial sums understate distance, so this row must be dropped
            // outright rather than recorded with a bogus value.
            pruned = true;
            break;
          }
        }
        if (pruned) continue;

        near.push({ label, d: Math.sqrt(sum) });
        near.sort((a, b) => a.d - b.d);
        if (near.length > K) near.pop();
      }
    }

    if (!near.length) return null;

    // Distance-gated Softmax Neural Head when >= 2 classes are trained
    if (this.neuralHead) {
      const nn = this.#predictSoftmax(features);
      if (nn && nn.confidence >= 0.55) {
        return { label: nn.label, confidence: nn.confidence, distance: near[0].d, method: "softmax-nn" };
      }
    }

    // Distance-weighted vote fallback (single class or low neural margin)
    const votes = new Map();
    let totalWeight = 0;
    for (const { label, d } of near) {
      const weight = 1 / (d + 0.05);
      votes.set(label, (votes.get(label) || 0) + weight);
      totalWeight += weight;
    }

    let best = null;
    let bestWeight = 0;
    for (const [label, weight] of votes) {
      if (weight > bestWeight) {
        best = label;
        bestWeight = weight;
      }
    }

    return { label: best, confidence: bestWeight / totalWeight, distance: near[0].d };
  }

  /**
   * Serialise to the project's training format — one JSON object per line,
   * identical to what capture_gesture_dataset.py appends.
   */
  toJSONL() {
    const lines = [];
    for (const [label, rows] of this.samples) {
      const displayText = this.customPhrases.get(label);
      for (const row of rows) {
        const entry = { label, handedness: row.h, landmarks: row.lm };
        if (displayText) entry.display_text = displayText;
        lines.push(JSON.stringify(entry));
      }
    }
    return lines.join("\n") + (lines.length ? "\n" : "");
  }

  /** Merge samples from an exported JSONL file. */
  fromJSONL(text) {
    let added = 0;
    let customUpdated = false;
    for (const line of text.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const record = JSON.parse(trimmed);
        const lm = record.landmarks;
        if (!Array.isArray(lm) || lm.length !== 21 || !record.label) continue;
        if (record.label.startsWith(CUSTOM_PREFIX)) {
          const phrase = typeof record.display_text === "string" && record.display_text.trim()
            ? record.display_text.trim()
            : record.label.slice(CUSTOM_PREFIX.length).replace(/_/g, " ");
          if (phrase && !this.customPhrases.has(record.label)) {
            this.customPhrases.set(record.label, phrase);
            customUpdated = true;
          }
        }
        const rows = this.samples.get(record.label) || [];
        if (rows.length >= MAX_SAMPLES) continue;
        rows.push({
          lm: lm.map((p) => [round(+p[0]), round(+p[1]), round(+p[2] || 0)]),
          h: record.handedness === "Left" ? "Left" : "Right",
        });
        this.samples.set(record.label, rows);
        added += 1;
      } catch {
        /* Skip malformed lines rather than abandoning the whole import. */
      }
    }
    for (const label of this.samples.keys()) this.#rebuild(label);
    this.#fitNeuralHead();
    if (customUpdated) this.#saveCustomPhrases();
    this.#save();
    return added;
  }
}

const MAX_SEQ_CLIPS = 12;
const SEQ_MATCH_SIMILARITY = 0.87;

function cosineSimilarity(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-6 || nb < 1e-6) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function clipDisplacement(frames) {
  if (!frames || frames.length < 2) return 0;
  const f0 = frames[0];
  const palm = f0.palm >= 1 ? f0.palm : 1;
  let maxDisp = 0;
  for (const f of frames) {
    const dIdx = Math.hypot((f.ix - f0.ix) / palm, (f.iy - f0.iy) / palm);
    const dW = Math.hypot((f.wx - f0.wx) / palm, (f.wy - f0.wy) / palm);
    const dTwo = f.twoHands ? Math.abs((f.dx2 - (f0.dx2 || 0)) / palm) : 0;
    if (dIdx > maxDisp) maxDisp = dIdx;
    if (dW > maxDisp) maxDisp = dW;
    if (dTwo > maxDisp) maxDisp = dTwo;
  }
  return maxDisp;
}

/**
 * Personal dynamic sequence recorder: stores 1-hand and 2-hand motion clips
 * in localStorage (`gesture_sequences.jsonl`) and matches live trajectories
 * against recorded clips using 128-feature cosine similarity.
 */
export class SequenceRecorder {
  constructor() {
    /** @type {Map<string, object[][]>} label -> list of frame arrays */
    this.clips = new Map();
    /** @type {Map<string, Float32Array[]>} */
    this.features = new Map();
    this.#load();
  }

  #load() {
    try {
      const raw = localStorage.getItem(SEQ_STORAGE_KEY);
      if (!raw) return;
      for (const [label, rows] of Object.entries(JSON.parse(raw))) {
        if (!Array.isArray(rows)) continue;
        const valid = rows.filter((clip) => Array.isArray(clip) && clip.length >= 4);
        if (valid.length) {
          this.clips.set(label, valid);
          this.features.set(label, valid.map((clip) => framesToSequenceFeatures(clip)));
        }
      }
    } catch {}
  }

  #save() {
    try {
      localStorage.setItem(SEQ_STORAGE_KEY, JSON.stringify(Object.fromEntries(this.clips)));
      return true;
    } catch {
      return false;
    }
  }

  countFor(label) {
    return this.clips.get(label)?.length || 0;
  }

  get total() {
    let n = 0;
    for (const list of this.clips.values()) n += list.length;
    return n;
  }

  addClip(label, frames) {
    if (!label || !Array.isArray(frames) || frames.length < 4) return false;
    const compact = frames.map((f) => ({
      t: round(f.t - frames[0].t),
      ix: round(f.ix),
      iy: round(f.iy),
      px: round(f.px),
      py: round(f.py),
      wx: round(f.wx),
      wy: round(f.wy),
      palm: round(f.palm),
      states: f.states,
      twoHands: Boolean(f.twoHands),
      dx2: round(f.dx2 || 0),
      dy2: round(f.dy2 || 0),
      tipDist: round(f.tipDist || 0),
    }));
    const list = this.clips.get(label) || [];
    const feats = this.features.get(label) || [];
    if (list.length >= MAX_SEQ_CLIPS) {
      list.shift();
      feats.shift();
    }
    list.push(compact);
    feats.push(framesToSequenceFeatures(compact));
    this.clips.set(label, list);
    this.features.set(label, feats);
    return this.#save();
  }

  predict(frames) {
    if (!this.total || !frames || frames.length < 6) return null;
    if (clipDisplacement(frames) < 0.35) return null;
    const probe = framesToSequenceFeatures(frames);

    let bestLabel = null;
    let bestSim = -1;
    for (const [label, vecs] of this.features) {
      for (const vec of vecs) {
        const sim = cosineSimilarity(probe, vec);
        if (sim > bestSim) {
          bestSim = sim;
          bestLabel = label;
        }
      }
    }
    if (!bestLabel || bestSim < SEQ_MATCH_SIMILARITY) return null;
    return { label: bestLabel, confidence: bestSim };
  }

  clear(label) {
    if (label) {
      this.clips.delete(label);
      this.features.delete(label);
    } else {
      this.clips.clear();
      this.features.clear();
    }
    this.#save();
  }

  toJSONL() {
    const lines = [];
    for (const [label, list] of this.clips) {
      for (const frames of list) {
        lines.push(JSON.stringify({ label, type: "sequence", frames }));
      }
    }
    return lines.join("\n") + (lines.length ? "\n" : "");
  }

  /** Merge motion sequence clips from an exported gesture_sequences.jsonl file. */
  fromJSONL(text) {
    let added = 0;
    for (const line of String(text || "").split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const record = JSON.parse(trimmed);
        if (
          !record?.label ||
          !Array.isArray(record.frames) ||
          record.frames.length < 4
        ) {
          continue;
        }
        const valid = record.frames.every(
          (f) =>
            f &&
            typeof f.t === "number" &&
            typeof f.ix === "number" &&
            typeof f.iy === "number" &&
            Array.isArray(f.states),
        );
        if (!valid) continue;
        if (this.addClip(String(record.label), record.frames)) {
          added += 1;
        }
      } catch {
        /* Skip malformed lines rather than failing the whole import. */
      }
    }
    return added;
  }
}

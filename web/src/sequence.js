/**
 * Sliding-window Temporal Sequence Neural Network for dynamic gestures
 * (J, Z, WAVE_HELLO), mirroring src/sequence_model.py.
 *
 * Uses a 96-feature (8 resampled frames x 12 kinematic features) dense MLP
 * (96 -> 64 ReLU -> 32 ReLU -> 4 Softmax) trained on biomechanical trajectories
 * and exported as public/model/sequence_mlp.json.
 */

import {
  INDEX_TIP,
  PINKY_TIP,
  WRIST,
  fingerStates,
  palmSize,
} from "./geometry.js?v=15";
import { MotionTracker } from "./motion.js?v=15";

const WINDOW_MS = 850;
const MIN_FRAMES = 6;
const NUM_STEPS = 8;
const FEATURES_PER_STEP = 12;
export const SEQUENCE_FEATURE_LENGTH = NUM_STEPS * FEATURES_PER_STEP;
const COOLDOWN_MS = 950;
const MIN_CONFIDENCE = 0.78;
const MIN_MARGIN = 0.25;

function relu(v) {
  for (let i = 0; i < v.length; i += 1) {
    if (v[i] < 0) v[i] = 0;
  }
  return v;
}

function softmax(v) {
  let max = -Infinity;
  for (let i = 0; i < v.length; i += 1) {
    if (v[i] > max) max = v[i];
  }
  let sum = 0;
  for (let i = 0; i < v.length; i += 1) {
    v[i] = Math.exp(v[i] - max);
    sum += v[i];
  }
  for (let i = 0; i < v.length; i += 1) v[i] /= sum;
  return v;
}

function dense(input, layer) {
  const { weights, bias } = layer;
  const out = new Float64Array(bias.length);
  out.set(bias);
  for (let i = 0; i < input.length; i += 1) {
    const x = input[i];
    if (x === 0) continue;
    const row = weights[i];
    for (let j = 0; j < out.length; j += 1) {
      out[j] += x * row[j];
    }
  }
  return out;
}

/**
 * Uniformly resample variable-length frames into NUM_STEPS x 12 kinematic features.
 * Matches frames_to_sequence_features() in src/sequence_model.py.
 */
export function framesToSequenceFeatures(frames) {
  const n = frames.length;
  const out = new Float32Array(SEQUENCE_FEATURE_LENGTH);
  if (n < 2) return out;

  const f0 = frames[0];
  const palm0 = f0.palm >= 1.0 ? f0.palm : 1.0;

  for (let step = 0; step < NUM_STEPS; step += 1) {
    const idx = Math.round((step * (n - 1)) / (NUM_STEPS - 1));
    const f = frames[idx];
    const base = step * FEATURES_PER_STEP;
    out[base + 0] = (f.ix - f0.ix) / palm0;
    out[base + 1] = (f.iy - f0.iy) / palm0;
    out[base + 2] = (f.px - f0.px) / palm0;
    out[base + 3] = (f.py - f0.py) / palm0;
    out[base + 4] = (f.wx - f0.wx) / palm0;
    out[base + 5] = (f.wy - f0.wy) / palm0;
    out[base + 6] = f.states[0] === "extended" ? 1 : 0;
    out[base + 7] = f.states[1] === "extended" ? 1 : 0;
    out[base + 8] = f.states[2] === "extended" ? 1 : 0;
    out[base + 9] = f.states[3] === "extended" ? 1 : 0;
    out[base + 10] = f.states[4] === "extended" ? 1 : 0;
    out[base + 11] = Math.min(1.5, Math.max(0.0, (f.t - f0.t) / WINDOW_MS));
  }
  return out;
}

export class SequenceClassifier {
  constructor(spec = null) {
    this.frames = [];
    this.cooldownUntil = 0;
    this.fallback = new MotionTracker();
    this.labels = null;
    this.layers = null;
    this.mean = null;
    this.scale = null;
    this.metadata = {};

    if (spec) {
      if (spec.format !== "dense-mlp-v2" || spec.n_features !== SEQUENCE_FEATURE_LENGTH) {
        throw new Error(`Invalid sequence model spec: ${spec.format}`);
      }
      this.labels = spec.labels;
      this.layers = spec.layers;
      this.mean = spec.standardizer ? Float64Array.from(spec.standardizer.mean) : null;
      this.scale = spec.standardizer ? Float64Array.from(spec.standardizer.scale) : null;
      this.metadata = spec.source_metadata || {};
    }
  }

  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Could not load sequence model (${response.status})`);
    }
    return new SequenceClassifier(await response.json());
  }

  get ready() {
    return Boolean(this.layers && this.labels);
  }

  reset() {
    this.frames.length = 0;
    this.fallback.reset();
  }

  predictFeatures(features) {
    if (!this.ready) return { label: null, confidence: 0 };
    let activations = features;
    if (this.mean) {
      const std = new Float64Array(activations.length);
      for (let i = 0; i < activations.length; i += 1) {
        std[i] = (activations[i] - this.mean[i]) / this.scale[i];
      }
      activations = std;
    }
    for (let i = 0; i < this.layers.length; i += 1) {
      activations = dense(activations, this.layers[i]);
      if (i < this.layers.length - 1) relu(activations);
    }
    const probs = softmax(activations);
    let best = 0;
    let second = -1;
    for (let i = 1; i < probs.length; i += 1) {
      if (probs[i] > probs[best]) {
        second = best;
        best = i;
      } else if (second === -1 || probs[i] > probs[second]) {
        second = i;
      }
    }
    const label = this.labels[best];
    const confidence = probs[best];
    const margin = second === -1 ? confidence : confidence - probs[second];
    if (label === "STATIC" || confidence < MIN_CONFIDENCE || margin < MIN_MARGIN) {
      return { label: null, confidence };
    }
    return { label, confidence };
  }

  update(pixels, handedness, now = Date.now()) {
    if (!this.ready) {
      return this.fallback.update(pixels, handedness, now);
    }

    if (!pixels || pixels.length < 21) {
      this.reset();
      return null;
    }

    const palm = palmSize(pixels);
    if (palm < 8) return null;

    const states = fingerStates(pixels, handedness);
    const wrist = pixels[WRIST];
    const indexTip = pixels[INDEX_TIP];
    const pinkyTip = pixels[PINKY_TIP];

    this.frames.push({
      t: now,
      ix: indexTip.x,
      iy: indexTip.y,
      px: pinkyTip.x,
      py: pinkyTip.y,
      wx: wrist.x,
      wy: wrist.y,
      palm,
      states,
    });

    while (this.frames.length && now - this.frames[0].t > WINDOW_MS) {
      this.frames.shift();
    }

    if (now < this.cooldownUntil || this.frames.length < MIN_FRAMES) {
      return null;
    }

    const feats = framesToSequenceFeatures(this.frames);
    const { label, confidence } = this.predictFeatures(feats);
    if (!label) return null;

    const mapped = label === "WAVE_HELLO" ? "HELLO" : label;
    this.cooldownUntil = now + COOLDOWN_MS;
    this.frames.length = 0;
    return { label: mapped, confidence, source: "sequence-nn" };
  }
}

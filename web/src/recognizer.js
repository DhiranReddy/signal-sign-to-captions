/**
 * Fuses the three sources of evidence into one reading.
 *
 * Priority, highest first:
 *   1. your calibration samples — recorded from your own hand; a near-copy
 *                                 always wins, a looser match only when the
 *                                 model is not confident about another label
 *                                 or about "between signs"
 *   2. the trained MLP          — whatever it knows, when confident
 *   3. the geometric rules      — phrases and digits the model cannot say;
 *                                 letters only when the model is off
 *
 * Measured on 1,682 held-out photos (letters) plus synthetic between-sign
 * poses, ALL mode:
 *   rules-first phrases + rule-letter fallback (old): 62% right, 38% wrong,
 *     92% of between-sign poses captioned
 *   this order, one network, model threshold 0.7:      91% right, 5% wrong, 42%
 *   this order, 3-seed ensemble, threshold 0.6:        92% right, 4.5% wrong, 41%
 * (Averaging seeds lowers the top probability, so the ensemble's threshold is
 * lower; it beats the single network at 0.6, 0.65 and 0.7 alike.)
 * Static phrase rules fired on a third of all letter photos (FOOD on E/M/O,
 * YES on A, OK on F, PLEASE on C) and used to outrank a model that had read
 * the letter correctly; rule letters alone are 27% accurate. Phrases that
 * share a letter's handshape are still reachable in Words mode. A real open
 * palm is NO_SIGN to the model, so HELLO still comes from the rules.
 */

import { landmarksToFeatures } from "./features.js?v=36";
import { SequenceClassifier } from "./sequence.js?v=36";
import { classifyByRules } from "./rules.js?v=36";

const SMOOTH_WINDOW = 5;
const MIN_VOTES = 3;

/** Deterministic geometry earns more trust than a probabilistic guess. */
const RULE_CONFIDENCE = 0.9;
/** Personal samples must clear this before they override the rules. */
const PERSONAL_MIN = 0.6;
/** Feature distance below which a taught sample beats a confident model (99%+ precise). */
const PERSONAL_EXACT = 0.5;
/** The model must be clearly confident before it speaks. */
const MODEL_MIN = 0.6;

function categoryFor(label) {
  if (!label) return "none";
  if (label.length === 1 && /[A-Z]/.test(label)) return "letter";
  if (label.length === 1 && /[0-9]/.test(label)) return "number";
  return "phrase";
}

export class Recognizer {
  /**
   * @param {object} options
   * @param {import("./classifier.js").GestureClassifier} options.classifier
   * @param {import("./calibration.js").Calibration} options.calibration
   */
  constructor({ classifier, calibration, motion = new SequenceClassifier() }) {
    this.classifier = classifier;
    this.calibration = calibration;
    this.motion = motion;
    this.useModel = true;
    this.mode = "all";
    this.history = [];
  }

  setMode(mode) {
    this.mode = mode;
    this.classifier?.setMode(mode);
    this.reset();
  }

  reset() {
    this.history.length = 0;
    this.classifier?.reset();
    this.motion?.reset();
  }

  #allowed(label) {
    if (!label) return false;
    if (this.mode === "words") return label.length > 1;
    if (this.mode === "letters") return label.length === 1;
    if (this.mode === "numbers") return /^[0-9]$/.test(label);
    return true;
  }

  /**
   * @param {{x:number,y:number,z:number}[]|null} landmarks normalized 0-1, as
   *   the detector reports them — the same convention the feature extractor and
   *   the model use. Pixel coordinates for the geometric rules are derived here.
   * @param {string} handedness as reported by the detector
   * @returns {{label: string|null, confidence: number, category: string,
   *            source: "you"|"rules"|"model"|null}}
   */
  recognize(landmarks, handedness, width, height, now = Date.now(), secondaryLandmarks = null) {
    if (!landmarks) {
      this.reset();
      return { label: null, confidence: 0, category: "none", source: null, runnerUp: null };
    }

    if (this.motion) {
      const pixels = landmarks.map((p) => ({ x: p.x * width, y: p.y * height }));
      const secondaryPixels = secondaryLandmarks
        ? secondaryLandmarks.map((p) => ({ x: p.x * width, y: p.y * height }))
        : null;
      const dynamic = this.motion.update(pixels, handedness, now, secondaryPixels);
      if (dynamic && this.#allowed(dynamic.label)) {
        // Motion/sequence gestures fire cleanly after a brief trajectory (e.g. I -> J),
        // so return directly without letting preceding static frames outvote them.
        this.history.length = 0;
        return {
          label: dynamic.label,
          confidence: dynamic.confidence,
          category: categoryFor(dynamic.label),
          source: dynamic.source || "motion",
          twoHands: Boolean(dynamic.twoHands),
          runnerUp: null,
        };
      }
    }

    const frame = this.#single(landmarks, handedness, width, height);
    if (!frame.label) {
      this.history.length = 0;
      return frame;
    }

    this.history.push(frame);
    if (this.history.length > SMOOTH_WINDOW) this.history.shift();
    if (this.history.length < MIN_VOTES) return frame;

    // Majority vote over the window, so one bad frame cannot commit a letter.
    const tally = new Map();
    for (const entry of this.history) {
      tally.set(entry.label, (tally.get(entry.label) || 0) + 1);
    }
    let winner = frame.label;
    let best = 0;
    for (const [label, count] of tally) {
      if (count > best) {
        winner = label;
        best = count;
      }
    }

    const agreeing = this.history.filter((e) => e.label === winner);
    const confidence =
      agreeing.reduce((sum, e) => sum + e.confidence, 0) / agreeing.length;
    const latest = agreeing[agreeing.length - 1];

    return {
      label: winner,
      confidence,
      category: categoryFor(winner),
      source: latest.source,
      runnerUp: latest.runnerUp || null,
    };
  }

  /** One frame, no smoothing. Exposed for testing. */
  #single(landmarks, handedness, width, height) {
    const none = { label: null, confidence: 0, category: "none", source: null, runnerUp: null };

    let sure = null;
    let between = false;
    if (this.useModel && this.classifier) {
      const guess = this.classifier.predict(landmarks, handedness, width, height);
      if (guess.label && guess.confidence >= MODEL_MIN && this.#allowed(guess.label)) sure = guess;
      between = Boolean(guess.rejected) && guess.confidence >= MODEL_MIN;
    }

    if (this.calibration?.isActive) {
      const features = landmarksToFeatures(landmarks, handedness, width, height);
      const personal = this.calibration.predict(features);
      // A taught sample wins when it is a near-copy of this pose, or when the
      // model is not confidently naming something else. Letting any nearby
      // sample win made teaching S caption 141 other letters as S, and
      // teaching all 26 dropped held-out accuracy from 92% to 84%.
      if (
        personal &&
        personal.confidence >= PERSONAL_MIN &&
        this.#allowed(personal.label) &&
        (personal.distance < PERSONAL_EXACT ||
          (sure ? sure.label === personal.label : !between))
      ) {
        return {
          label: personal.label,
          confidence: personal.confidence,
          category: categoryFor(personal.label),
          source: "you",
          runnerUp: null,
        };
      }
    }

    if (sure) {
      return {
        label: sure.label,
        confidence: sure.confidence,
        category: categoryFor(sure.label),
        source: "model",
        runnerUp: sure.runnerUp || null,
      };
    }

    const pixels = landmarks.map((p) => ({ x: p.x * width, y: p.y * height }));
    const rule = classifyByRules(pixels, handedness, this.mode);
    if (!rule || !this.#allowed(rule.label)) return none;
    // Rule letters (27% accurate on held-out photos) only stand in for an
    // absent model; when the model knows a label, its silence means "no".
    const modelOn = Boolean(this.useModel && this.classifier);
    const modelKnows =
      modelOn && (this.classifier.labels?.includes(rule.label) ?? rule.category === "letter");
    if (modelKnows) return none;
    return {
      label: rule.label,
      confidence: RULE_CONFIDENCE,
      category: rule.category,
      source: "rules",
      runnerUp: null,
    };
  }

  /** Test seam: single-frame result without the smoothing window. */
  recognizeFrame(landmarks, handedness, width, height) {
    return this.#single(landmarks, handedness, width, height);
  }
}

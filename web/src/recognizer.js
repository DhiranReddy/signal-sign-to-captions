/**
 * Fuses the three sources of evidence into one reading.
 *
 * Priority, highest first:
 *   1. your calibration samples — recorded from your own hand
 *   2. the trained MLP          — letters only, when confident
 *   3. the geometric rules      — everything else, and the fallback
 *
 * The model covers A-Z plus NO_SIGN, a trained "between two signs" class that
 * makes it stay silent instead of guessing a letter. It scores 89.8% under
 * 5-fold contiguous cross-validation on 8411 real photographs
 * (tools/fetch_dataset.py builds that set). Digits and phrases are not in its
 * vocabulary at all, so the rules own those outright and also catch anything
 * the model is unsure about or rejects.
 *
 * Which of the two is better on a given webcam is genuinely unknown — the
 * model's accuracy is measured on posed photos, a different distribution from
 * live video — so the model stays switchable rather than assumed correct.
 */

import { landmarksToFeatures } from "./features.js?v=27";
import { SequenceClassifier } from "./sequence.js?v=27";
import { classifyByRules } from "./rules.js?v=27";

const SMOOTH_WINDOW = 5;
const MIN_VOTES = 3;

/** Deterministic geometry earns more trust than a probabilistic guess. */
const RULE_CONFIDENCE = 0.9;
/** Personal samples must clear this before they override the rules. */
const PERSONAL_MIN = 0.6;
/** The model must be clearly confident before it outranks the rules. */
const MODEL_MIN = 0.7;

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

    if (this.calibration?.isActive) {
      const features = landmarksToFeatures(landmarks, handedness, width, height);
      const personal = this.calibration.predict(features);
      if (personal && personal.confidence >= PERSONAL_MIN && this.#allowed(personal.label)) {
        return {
          label: personal.label,
          confidence: personal.confidence,
          category: categoryFor(personal.label),
          source: "you",
          runnerUp: null,
        };
      }
    }

    const pixels = landmarks.map((p) => ({ x: p.x * width, y: p.y * height }));
    const rule = classifyByRules(pixels, handedness, this.mode);
    const modelCoversRulePhrase = Boolean(
      rule && this.classifier?.labels?.includes(rule.label),
    );

    // Outside Letters mode, curated phrase gestures (HELLO, YES, NO, OK, LOVE,
    // WATER, HELP, etc.) must outrank an A-Z-only MLP. If the trained MLP has
    // learned that phrase directly (expanded neural model), let it run first.
    if (
      this.mode !== "letters" &&
      rule?.category === "phrase" &&
      !modelCoversRulePhrase &&
      this.#allowed(rule.label)
    ) {
      return {
        label: rule.label,
        confidence: RULE_CONFIDENCE,
        category: rule.category,
        source: "rules",
        runnerUp: null,
      };
    }

    if (this.useModel && this.classifier) {
      const guess = this.classifier.predict(landmarks, handedness, width, height);
      if (guess.label && guess.confidence >= MODEL_MIN && this.#allowed(guess.label)) {
        return {
          label: guess.label,
          confidence: guess.confidence,
          category: categoryFor(guess.label),
          source: "model",
          runnerUp: guess.runnerUp || null,
        };
      }
    }

    if (rule && this.#allowed(rule.label)) {
      return {
        label: rule.label,
        confidence: RULE_CONFIDENCE,
        category: rule.category,
        source: "rules",
        runnerUp: null,
      };
    }

    return none;
  }

  /** Test seam: single-frame result without the smoothing window. */
  recognizeFrame(landmarks, handedness, width, height) {
    return this.#single(landmarks, handedness, width, height);
  }
}

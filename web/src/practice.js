/**
 * Interactive Practice & Live Finger-by-Finger Accuracy Coach.
 *
 * Compares live hand geometry (fingerStates, spread, orientation) against
 * canonical ASL descriptions in handshape.js to give actionable corrective cues,
 * track per-sign accuracy, and recommend signs for Personal Neural calibration.
 */

import { SHAPES } from "./handshape.js?v=34";
import {
  fingerStates,
  indexMiddleSpread,
  indexMiddleTogether,
  palmSize,
  pointingHorizontal,
} from "./geometry.js?v=34";

const STATS_STORAGE_KEY = "signal.practice.stats.v1";
const FINGER_NAMES = ["index", "middle", "ring", "pinky"];

export const PRACTICE_DECKS = {
  alphabet: {
    label: "Alphabet (A–Z)",
    items: Array.from({ length: 26 }, (_, i) => String.fromCharCode(65 + i)),
  },
  phrases: {
    label: "Call Phrases",
    items: ["HELLO", "YES", "NO", "PLEASE", "THANK_YOU", "LOVE", "OK", "HELP", "WATER", "STOP", "MORE", "GOODBYE"],
  },
  numbers: {
    label: "Numbers (0–9)",
    items: Array.from({ length: 10 }, (_, i) => String(i)),
  },
  weakest: {
    label: "Needs Practice",
    items: [],
  },
};

function joinList(parts) {
  if (parts.length <= 1) return parts[0] || "";
  if (parts.length === 2) return `${parts[0]} & ${parts[1]}`;
  return `${parts.slice(0, -1).join(", ")} & ${parts[parts.length - 1]}`;
}

/**
 * Compare live pixel landmarks against the target sign's canonical handshape
 * and return up to two short, actionable coaching tips.
 */
export function coachFeedback(targetLabel, pixels, handedness = "Right") {
  const shape = SHAPES[targetLabel];
  if (!pixels || pixels.length < 21 || palmSize(pixels) < 10) {
    return {
      aligned: false,
      tips: ["Show your hand clearly in front of the camera."],
    };
  }
  if (!shape) {
    return {
      aligned: false,
      tips: targetLabel === "STOP"
        ? ["Hold base palm flat, then chop your upper palm straight down onto it."]
        : targetLabel === "MORE"
          ? ["Bring both gathered hands inward until your fingertips meet."]
          : targetLabel === "GOODBYE"
            ? ["Nod your open palm up and down."]
            : ["Match the target sign shape and hold steady."],
    };
  }

  if (shape.motion === "j") {
    return { aligned: false, tips: ["Hold pinky up, then sweep down and hook up like J."] };
  }
  if (shape.motion === "z") {
    return { aligned: false, tips: ["Point index finger up, then trace a sharp Z zigzag."] };
  }

  const states = fingerStates(pixels, handedness); // [thumb, index, middle, ring, pinky]
  const needExtend = [];
  const needCurl = [];

  for (let i = 0; i < 4; i += 1) {
    const targetCode = shape.f[i]; // e | b | c
    const actual = states[i + 1];
    if (targetCode === "e" && actual !== "extended") {
      needExtend.push(FINGER_NAMES[i]);
    } else if (targetCode !== "e" && actual === "extended") {
      needCurl.push(FINGER_NAMES[i]);
    }
  }

  const tips = [];
  if (needExtend.length) {
    tips.push(`Extend ${joinList(needExtend)}`);
  }
  if (needCurl.length) {
    tips.push(`Curl ${joinList(needCurl)}`);
  }

  const thumb = states[0];
  if ((shape.t === "out" || shape.t === "up" || shape.t === "up-strong") && thumb !== "extended") {
    tips.push("Extend thumb out");
  } else if ((shape.t === "across" || shape.t === "tucked") && thumb === "extended") {
    tips.push("Tuck thumb across palm");
  }

  if (shape.s && indexMiddleTogether(pixels)) {
    tips.push("Spread index & middle apart");
  } else if (!shape.s && shape.f.startsWith("ee") && indexMiddleSpread(pixels)) {
    tips.push("Keep index & middle together");
  }

  if (shape.o === "right" && !pointingHorizontal(pixels, handedness)) {
    tips.push("Rotate hand sideways");
  }

  if (!tips.length) {
    return { aligned: true, tips: ["Great shape — hold steady to lock in!"] };
  }
  return { aligned: false, tips: tips.slice(0, 2) };
}

export class PracticeSession {
  constructor() {
    /** @type {Record<string, { hits: number, attempts: number, totalMs: number }>} */
    this.stats = this.#loadStats();
    this.deckId = "alphabet";
    this.queue = [...PRACTICE_DECKS.alphabet.items];
    this.index = 0;
    this.streak = 0;
    this.bestStreak = 0;
    this.sessionHits = 0;
    this.sessionAttempts = 0;
    this.promptStartedAt = Date.now();
  }

  #loadStats() {
    try {
      const raw = localStorage.getItem(STATS_STORAGE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  #saveStats() {
    try {
      localStorage.setItem(STATS_STORAGE_KEY, JSON.stringify(this.stats));
    } catch {
      /* Storage blocked or full — stats stay in memory. */
    }
  }

  get currentTarget() {
    if (!this.queue.length) return "A";
    return this.queue[this.index % this.queue.length];
  }

  get accuracyPct() {
    if (!this.sessionAttempts) return 0;
    return Math.round((this.sessionHits / this.sessionAttempts) * 100);
  }

  weakestLabels(limit = 6) {
    const scored = Object.entries(this.stats)
      .filter(([, s]) => s && s.attempts > 0)
      .map(([label, s]) => ({
        label,
        rate: s.hits / s.attempts,
        avgMs: s.hits ? s.totalMs / s.hits : 5000,
      }))
      .sort((a, b) => (a.rate - b.rate) || (b.avgMs - a.avgMs));

    if (scored.length >= 3) {
      return scored.slice(0, limit).map((item) => item.label);
    }
    return ["M", "N", "R", "S", "T", "K"];
  }

  setDeck(deckId, now = Date.now()) {
    this.deckId = PRACTICE_DECKS[deckId] ? deckId : "alphabet";
    const base = this.deckId === "weakest"
      ? this.weakestLabels(8)
      : [...PRACTICE_DECKS[this.deckId].items];
    this.queue = base.length ? base : [...PRACTICE_DECKS.alphabet.items];
    this.index = 0;
    this.promptStartedAt = now;
    return this.currentTarget;
  }

  recordHit(now = Date.now()) {
    const label = this.currentTarget;
    const elapsedMs = Math.max(100, Math.min(20000, now - this.promptStartedAt));
    const entry = this.stats[label] || { hits: 0, attempts: 0, totalMs: 0 };
    entry.hits += 1;
    entry.attempts += 1;
    entry.totalMs += elapsedMs;
    this.stats[label] = entry;

    this.sessionHits += 1;
    this.sessionAttempts += 1;
    this.streak += 1;
    if (this.streak > this.bestStreak) this.bestStreak = this.streak;
    this.#saveStats();
    return { label, elapsedMs };
  }

  skip(now = Date.now()) {
    const label = this.currentTarget;
    const entry = this.stats[label] || { hits: 0, attempts: 0, totalMs: 0 };
    entry.attempts += 1;
    this.stats[label] = entry;

    this.sessionAttempts += 1;
    this.streak = 0;
    this.#saveStats();
    return this.advance(now);
  }

  advance(now = Date.now()) {
    if (!this.queue.length) return "A";
    this.index = (this.index + 1) % this.queue.length;
    this.promptStartedAt = now;
    return this.currentTarget;
  }
}

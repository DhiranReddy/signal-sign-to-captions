/**
 * Dynamic motion-gesture tracker for signs that require movement through space:
 *   - J : pinky extended ("I" pose) tracing a downward curve and upward hook
 *   - Z : index extended ("1"/"D" pose) tracing a 3-stroke horizontal zigzag
 *   - HELLO : open hand waving horizontally across the frame
 *
 * All coordinates are converted to wrist-relative, palm-normalized space so
 * hand size and distance from the camera do not distort thresholds.
 */

import {
  INDEX_TIP,
  PINKY_TIP,
  WRIST,
  countExtended,
  fingerStates,
  palmSize,
} from "./geometry.js?v=33";

const WINDOW_MS = 850;
const MIN_FRAMES = 6;
const COOLDOWN_MS = 950;

export class MotionTracker {
  constructor() {
    /** @type {Array<{t: number, ix: number, iy: number, px: number, py: number, wx: number, palm: number, states: string[]}>} */
    this.frames = [];
    this.cooldownUntil = 0;
  }

  reset() {
    this.frames.length = 0;
  }

  /**
   * Push one frame of pixel-space landmarks and evaluate dynamic signs.
   * @param {Array<{x:number,y:number}>|null} pixels 21 landmarks in pixel space
   * @param {string} handedness "Left" or "Right"
   * @param {number} now timestamp in ms
   * @returns {{label: string, confidence: number}|null}
   */
  update(pixels, handedness, now = Date.now()) {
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
      ix: indexTip.x / palm,
      iy: indexTip.y / palm,
      px: pinkyTip.x / palm,
      py: pinkyTip.y / palm,
      wx: wrist.x / palm,
      palm,
      states,
    });

    while (this.frames.length && now - this.frames[0].t > WINDOW_MS) {
      this.frames.shift();
    }

    if (now < this.cooldownUntil || this.frames.length < MIN_FRAMES) {
      return null;
    }

    // Check J: pinky extended, middle & ring curled over most of the window
    const j = this.#detectJ();
    if (j) {
      this.cooldownUntil = now + COOLDOWN_MS;
      this.reset();
      return j;
    }

    // Check Z: index extended alone over most of the window
    const z = this.#detectZ();
    if (z) {
      this.cooldownUntil = now + COOLDOWN_MS;
      this.reset();
      return z;
    }

    // Check Wave HELLO: open palm oscillating horizontally
    const wave = this.#detectWave();
    if (wave) {
      this.cooldownUntil = now + COOLDOWN_MS;
      this.reset();
      return wave;
    }

    return null;
  }

  #detectJ() {
    const recent = this.frames;
    const matchCount = recent.filter((f) => {
      const [, idx, mid, ring, pinky] = f.states;
      return pinky === "extended" && idx !== "extended" && mid !== "extended" && ring !== "extended";
    }).length;
    if (matchCount < Math.ceil(recent.length * 0.65)) return null;

    // Pinky descends (y increases) then sweeps sideways and hooks slightly up (y decreases)
    let minY = Infinity;
    let maxY = -Infinity;
    let maxYIdx = -1;
    let minX = Infinity;
    let maxX = -Infinity;

    for (let i = 0; i < recent.length; i += 1) {
      const { px, py } = recent[i];
      if (py < minY) minY = py;
      if (py > maxY) {
        maxY = py;
        maxYIdx = i;
      }
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
    }

    const startY = recent[0].py;
    const endY = recent[recent.length - 1].py;
    const drop = maxY - startY;
    const xSpan = maxX - minX;
    const hookUp = maxY - endY;

    // Require downward stroke into lowest apex followed by lateral sweep & upward hook
    if (maxYIdx > 1 && maxYIdx < recent.length - 1 && drop >= 0.35 && xSpan >= 0.28 && hookUp >= 0.08) {
      return { label: "J", confidence: 0.92 };
    }
    return null;
  }

  #detectZ() {
    const recent = this.frames;
    const matchCount = recent.filter((f) => {
      const [, idx, mid, ring, pinky] = f.states;
      return idx === "extended" && mid !== "extended" && ring !== "extended" && pinky !== "extended";
    }).length;
    if (matchCount < Math.ceil(recent.length * 0.65)) return null;

    // Compute horizontal reversals (zigzag) and bounding box in normalized index-tip path
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let reversals = 0;
    let lastDir = 0;

    for (let i = 0; i < recent.length; i += 1) {
      const { ix, iy } = recent[i];
      if (ix < minX) minX = ix;
      if (ix > maxX) maxX = ix;
      if (iy < minY) minY = iy;
      if (iy > maxY) maxY = iy;

      if (i > 0) {
        const dx = ix - recent[i - 1].ix;
        if (Math.abs(dx) >= 0.06) {
          const dir = dx > 0 ? 1 : -1;
          if (lastDir !== 0 && dir !== lastDir) {
            reversals += 1;
          }
          lastDir = dir;
        }
      }
    }

    const xSpan = maxX - minX;
    const ySpan = maxY - minY;
    const downwardTrend = recent[recent.length - 1].iy - recent[0].iy;

    // A Z has >= 2 sharp horizontal direction changes while sweeping across X and descending in Y
    if (reversals >= 2 && xSpan >= 0.45 && ySpan >= 0.25 && downwardTrend >= 0.1) {
      return { label: "Z", confidence: 0.92 };
    }
    return null;
  }

  #detectWave() {
    const recent = this.frames;
    const openCount = recent.filter((f) => countExtended(f.states) >= 4).length;
    if (openCount < Math.ceil(recent.length * 0.7)) return null;

    let minWx = Infinity;
    let maxWx = -Infinity;
    let reversals = 0;
    let lastDir = 0;

    for (let i = 0; i < recent.length; i += 1) {
      const wx = recent[i].wx;
      if (wx < minWx) minWx = wx;
      if (wx > maxWx) maxWx = wx;
      if (i > 0) {
        const dx = wx - recent[i - 1].wx;
        if (Math.abs(dx) >= 0.08) {
          const dir = dx > 0 ? 1 : -1;
          if (lastDir !== 0 && dir !== lastDir) {
            reversals += 1;
          }
          lastDir = dir;
        }
      }
    }

    if (reversals >= 2 && maxWx - minWx >= 0.45) {
      return { label: "HELLO", confidence: 0.94 };
    }
    return null;
  }
}

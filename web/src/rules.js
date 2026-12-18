/**
 * Rule-based ASL recognition — a port of src/asl_alphabet.py, asl_numbers.py
 * and the phrase rules in common_phrases.py.
 *
 * This exists because the shipped MLP is degenerate: probed across thousands of
 * hand poses it answers HELP for 61% of them and never predicts 20 of its 47
 * labels at all. The rules are deterministic geometry, so they neither depend on
 * that model's lost training set nor collapse onto one class.
 *
 * Branch order is load-bearing — the first match wins, exactly as in Python.
 */

import {
  INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP, THUMB_TIP,
  allFingertipsTouch,
  countExtended,
  fingerStates,
  fingertipsPinch,
  indexMiddleCrossed,
  indexMiddleSpread,
  indexMiddleTogether,
  palmSize,
  pointingHorizontal,
  thumbBetweenIndexMiddle,
  WRIST,
} from "./geometry.js?v=38";

/** @returns {string|null} A-Z */
export function classifyLetter(lm, handedness) {
  const s = fingerStates(lm, handedness);
  const [thumb, index, middle, ring, pinky] = s;
  const ext = countExtended(s);

  if (allFingertipsTouch(lm)) return "O";

  if (pinky === "extended" && ext === 1 && thumb !== "extended") return "I";

  if (
    thumb === "extended" && pinky === "extended" &&
    index !== "extended" && middle !== "extended" && ring !== "extended"
  ) return "Y";

  if (
    thumb === "extended" && index === "extended" &&
    middle !== "extended" && ring !== "extended" && pinky !== "extended"
  ) return "L";

  if (
    index === "extended" && middle === "extended" &&
    ring !== "extended" && pinky !== "extended" && indexMiddleSpread(lm)
  ) return "V";

  if (
    index === "extended" && middle === "extended" &&
    ring !== "extended" && pinky !== "extended" && indexMiddleTogether(lm)
  ) return "U";

  if (
    (index === "extended" || index === "bent") &&
    (middle === "extended" || middle === "bent") &&
    indexMiddleCrossed(lm)
  ) return "R";

  if (index === "extended" && middle === "extended" && thumbBetweenIndexMiddle(lm)) return "K";

  if (
    index === "extended" && middle === "extended" &&
    ring === "extended" && pinky !== "extended"
  ) return "W";

  if (
    index === "extended" && middle === "extended" &&
    ring === "extended" && pinky === "extended" && thumb !== "extended"
  ) return "B";

  if (
    fingertipsPinch(lm, THUMB_TIP, INDEX_TIP) &&
    middle === "extended" && ring === "extended" && pinky === "extended"
  ) return "F";

  if (
    index === "extended" && ext === 1 &&
    (thumb === "bent" || thumb === "curled") &&
    middle === "curled" && ring === "curled" && pinky === "curled"
  ) return "D";

  if (
    index === "extended" && pointingHorizontal(lm) &&
    middle === "curled" && ring === "curled" && pinky === "curled"
  ) return "G";

  if (
    index === "extended" && middle === "extended" &&
    indexMiddleTogether(lm) && pointingHorizontal(lm)
  ) return "H";

  if (index === "bent" && middle === "curled" && ring === "curled" && pinky === "curled") {
    return "X";
  }

  if (
    ext >= 2 && ext <= 3 && thumb !== "extended" &&
    !(index === "extended" && middle === "extended" &&
      ring === "extended" && pinky === "extended")
  ) {
    const bentCount = s.slice(1).filter((f) => f === "bent").length;
    if (bentCount >= 1 || (ext === 3 && pinky !== "extended")) return "C";
  }

  if (
    ext === 0 && (thumb === "bent" || thumb === "curled") &&
    s.slice(1).every((f) => f === "curled")
  ) return "A";

  if (ext === 0 && thumb === "curled") return "S";
  if (ext === 0 && thumb === "bent" && thumbBetweenIndexMiddle(lm)) return "T";

  if (
    s.slice(1).every((f) => f === "curled" || f === "bent") &&
    thumb === "bent" && ext === 0
  ) return "E";

  if (
    thumb === "curled" && index === "bent" && middle === "bent" &&
    ring === "bent" && pinky === "curled"
  ) return "M";

  if (
    thumb === "curled" && index === "bent" && middle === "bent" &&
    ring === "curled" && pinky === "curled"
  ) return "N";

  if (index === "extended" && middle === "extended" && thumbBetweenIndexMiddle(lm)) {
    if (lm[INDEX_TIP].y > lm[WRIST].y) return "P";
  }

  if (
    thumb === "extended" && index === "extended" &&
    middle === "curled" && ring === "curled" && pinky === "curled"
  ) {
    if (lm[INDEX_TIP].y > lm[WRIST].y) return "Q";
  }

  if (
    index === "extended" && ext === 1 &&
    middle === "curled" && ring === "curled" && pinky === "curled" &&
    thumb !== "extended"
  ) return "Z";

  return null;
}

/**
 * @returns {string|null} 0-9, by the standard ASL handshapes.
 * 6-9 touch the thumb to one fingertip with the other three fingers up
 * (6 pinky, 7 ring, 8 middle, 9 index). 0, 2, 4 and 9 share their handshape
 * with O, V, B and F, so they are only reachable in Numbers mode.
 * Mirrors classify_number in src/asl_numbers.py.
 */
export function classifyNumber(lm, handedness) {
  const s = fingerStates(lm, handedness);
  const [thumb, index, middle] = s;
  const up = s.slice(1).map((f) => f === "extended"); // index, middle, ring, pinky
  const ext = countExtended(s);

  if (allFingertipsTouch(lm)) return "0";

  for (const [digit, tip, finger] of [["6", PINKY_TIP, 3], ["7", RING_TIP, 2], ["8", MIDDLE_TIP, 1], ["9", INDEX_TIP, 0]]) {
    const othersUp = up.every((u, k) => k === finger || u);
    if (othersUp && fingertipsPinch(lm, THUMB_TIP, tip, 0.35)) return digit;
  }

  if (index === "extended" && ext === 1 && thumb !== "extended") return "1";
  if (
    index === "extended" && middle === "extended" && ext === 2 &&
    thumb !== "extended" && indexMiddleSpread(lm)
  ) return "2";
  if (thumb === "extended" && index === "extended" && middle === "extended" && ext === 2) return "3";
  if (ext === 4 && thumb !== "extended") return "4";
  if (ext === 4 && thumb === "extended") return "5";
  return null;
}

/**
 * Phrase gestures.
 *
 * Chosen to be guessable rather than inherited: a thumb up means yes, a thumb
 * down means no, a raised palm is a wave. Where a sign is already universal
 * (thumbs up, OK, I-love-you) it is used as-is; the rest pair an iconic shape
 * with the meaning, so the guide can explain each one in a single line.
 *
 * Only three shapes are genuinely unclaimed — thumb up, thumb down and
 * I-love-you — and those read correctly in any mode. The rest overlap a letter
 * or digit and win only because phrases are matched first: horns also satisfies
 * the (very loose) rule for C, the OK ring matches F and 9, an open palm
 * matches 5. That is the trade the mode switch exists for — use Letters mode
 * when fingerspelling.
 */
export function classifyPhrase(lm, handedness) {
  const s = fingerStates(lm, handedness);
  const [thumb, index, middle, ring, pinky] = s;
  const ext = countExtended(s);
  const palm = palmSize(lm);
  const curled = (f) => f !== "extended";

  // --- gathered fingertips: pinching food toward the mouth
  const tips = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP];
  let cx = 0;
  let cy = 0;
  for (const t of tips) {
    cx += lm[t].x;
    cy += lm[t].y;
  }
  const centre = { x: cx / tips.length, y: cy / tips.length };
  const gathered = tips.every(
    (t) => Math.hypot(lm[t].x - centre.x, lm[t].y - centre.y) < palm * 0.5,
  );
  if (gathered && thumb === "curled" && ext === 0) return "FOOD";

  // --- OK ring: thumb and index meet, the other three stay up
  if (
    fingertipsPinch(lm, THUMB_TIP, INDEX_TIP) &&
    middle === "extended" && ring === "extended" && pinky === "extended"
  ) return "OK";

  // --- I-love-you: thumb, index and pinky out together
  if (
    thumb === "extended" && index === "extended" && pinky === "extended" &&
    curled(middle) && curled(ring)
  ) return "LOVE";

  // --- horns: the same two fingers without the thumb, so the pair never
  //     collides with I-love-you
  if (
    index === "extended" && pinky === "extended" &&
    thumb !== "extended" && curled(middle) && curled(ring)
  ) return "HELP";

  // --- thumb alone: up means yes, down means no
  if (thumb === "extended" && ext === 0) {
    return lm[THUMB_TIP].y < lm[WRIST].y ? "YES" : "NO";
  }

  // --- W with the thumb out, so it reads as water rather than the letter
  if (
    thumb === "extended" &&
    index === "extended" && middle === "extended" && ring === "extended" &&
    pinky !== "extended"
  ) return "WATER";

  // --- pointing sideways, at the person you are talking to
  if (
    index === "extended" && ext === 1 &&
    curled(middle) && curled(ring) && curled(pinky) &&
    pointingHorizontal(lm)
  ) return "YOU";

  // --- a flat hand moving out from the chin
  if (
    index === "extended" && middle === "extended" &&
    ring === "extended" && pinky === "extended" &&
    indexMiddleTogether(lm) && pointingHorizontal(lm)
  ) return "THANK_YOU";

  // --- an open hand held up: spread waves hello, together asks please
  if (s.every((f) => f === "extended")) {
    return indexMiddleSpread(lm) ? "HELLO" : "PLEASE";
  }

  return null;
}

export const MODE_ALL = "all";
export const MODE_WORDS = "words";
export const MODE_LETTERS = "letters";
export const MODE_NUMBERS = "numbers";

/**
 * Phrases that outrank a letter in mixed mode. All of them, because a phrase
 * is the likelier intent in conversation, and Letters mode is one keystroke
 * away when fingerspelling.
 */
const UNIQUE_PHRASES = new Set([
  "YES", "NO", "LOVE", "HELP", "OK", "HELLO",
  "PLEASE", "YOU", "THANK_YOU", "WATER", "FOOD",
]);

/**
 * Combined rule verdict, mirroring classify_gesture() in gesture_classifier.py.
 * @returns {{label: string, category: string}|null}
 */
export function classifyByRules(lm, handedness, mode = MODE_ALL) {
  const phrase = classifyPhrase(lm, handedness);
  const number = classifyNumber(lm, handedness);
  const letter = classifyLetter(lm, handedness);

  const asPhrase = phrase ? { label: phrase, category: "phrase" } : null;
  const asLetter = letter ? { label: letter, category: "letter" } : null;
  const asNumber = number ? { label: number, category: "number" } : null;

  if (mode === MODE_NUMBERS) return asNumber;
  if (mode === MODE_WORDS) return asPhrase || asLetter || asNumber;
  if (mode === MODE_LETTERS) return asLetter || asNumber || asPhrase;

  if (phrase && UNIQUE_PHRASES.has(phrase)) return asPhrase;
  return asLetter || asNumber || asPhrase;
}

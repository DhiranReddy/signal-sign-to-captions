/**
 * Hands-Free Studio Command Gate.
 *
 * Allows a signer to control captioning (Space, Backspace/Undo, Speak Aloud,
 * Clear) across the room without touching the keyboard. Commands activate ONLY
 * when one hand is held upright flat open (command gate) while the other hand
 * holds one of four distinct command shapes — preventing false triggers during
 * normal 1-hand signing or 2-hand STOP / MORE signs.
 */

import {
  THUMB_TIP,
  MIDDLE_TIP,
  WRIST,
  countExtended,
  fingerStates,
  palmSize,
} from "./geometry.js?v=28";

export const CMD_SPACE = "CMD_SPACE";
export const CMD_BACK = "CMD_BACK";
export const CMD_SPEAK = "CMD_SPEAK";
export const CMD_CLEAR = "CMD_CLEAR";

export const COMMAND_META = {
  [CMD_SPACE]: {
    label: "Command: Space",
    hint: "Space / Commit word",
    holdMultiplier: 1.0,
  },
  [CMD_BACK]: {
    label: "Command: Undo / Back",
    hint: "Undo last word or backspace",
    holdMultiplier: 1.0,
  },
  [CMD_SPEAK]: {
    label: "Command: Speak",
    hint: "Read transcript aloud",
    holdMultiplier: 1.0,
  },
  [CMD_CLEAR]: {
    label: "Command: Clear",
    hint: "Clear transcript",
    holdMultiplier: 1.45,
  },
};

/**
 * Check if a hand is acting as an upright open-palm command modifier
 * (all four fingers extended vertically above the wrist).
 */
export function isCommandGatePalm(pixels, handedness = "Right") {
  if (!pixels || pixels.length < 21) return false;
  if (palmSize(pixels) < 12) return false;
  if (pixels[MIDDLE_TIP].y >= pixels[WRIST].y) return false;

  const [, index, middle, ring, pinky] = fingerStates(pixels, handedness);
  return (
    index === "extended" &&
    middle === "extended" &&
    ring === "extended" &&
    pinky === "extended"
  );
}

/**
 * Match the non-gate hand against the four studio command shapes.
 * Accepts pixel-space 21-landmark array.
 */
export function classifyCommandPose(pixels, handedness = "Right") {
  if (!pixels || pixels.length < 21) return null;
  if (palmSize(pixels) < 12) return null;

  const s = fingerStates(pixels, handedness);
  const [thumb, index, middle, ring, pinky] = s;
  const ext = countExtended(s);

  // 1. Fist -> Backspace / Undo
  if (ext === 0 && thumb !== "extended") {
    return CMD_BACK;
  }

  // 2. Thumb up -> Read transcript aloud
  if (ext === 0 && thumb === "extended" && pixels[THUMB_TIP].y < pixels[WRIST].y) {
    return CMD_SPEAK;
  }

  // 3. Index up (no thumb/middle/ring/pinky) -> Space / Commit
  if (ext === 1 && index === "extended" && thumb !== "extended") {
    return CMD_SPACE;
  }

  // 4. Shaka / Y (thumb + pinky out, middle 3 fingers closed) -> Clear transcript
  if (
    thumb === "extended" &&
    pinky === "extended" &&
    index !== "extended" &&
    middle !== "extended" &&
    ring !== "extended"
  ) {
    return CMD_CLEAR;
  }

  return null;
}

/**
 * Evaluate two pixel-space hands symmetrically so left- and right-handed signers
 * can hold the open-palm modifier on either hand.
 *
 * Returns `{ armed: boolean, command: string|null, meta: object|null }`.
 * When BOTH hands are open palms, `armed` stays false so 2-hand STOP / waves work.
 */
export function detectStudioCommand(
  handA,
  handednessA,
  handB,
  handednessB,
) {
  if (!handA || !handB) return { armed: false, command: null, meta: null };

  const aGate = isCommandGatePalm(handA, handednessA);
  const bGate = isCommandGatePalm(handB, handednessB);

  // Both open palms -> normal two-hand signs (e.g. STOP), not command gate.
  if (aGate && bGate) return { armed: false, command: null, meta: null };
  if (!aGate && !bGate) return { armed: false, command: null, meta: null };

  const command = bGate
    ? classifyCommandPose(handA, handednessA)
    : classifyCommandPose(handB, handednessB);

  return {
    armed: true,
    command,
    meta: command ? COMMAND_META[command] : null,
  };
}

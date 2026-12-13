/**
 * Hold-to-commit: a reading must stay the same for holdMs before it is typed,
 * then the same sign is suppressed for a cooldown so a resting hand does not
 * repeat it. A short neutral pause (no sign, or no hand) re-arms it, which is
 * how double letters ("LL") are signed.
 *
 * Pure functions over a plain state object, shared by main.js and the
 * fingerspelling simulator (tools/eval_spelling.py), so what is measured is
 * what ships.
 */

export const COOLDOWN_MS = 600;
export const NEUTRAL_RESET_MS = 150;

/** Fresh state; main.js keeps these fields on its own `state`. */
export function holdState() {
  return { currentLabel: null, holdStart: 0, cooldownUntil: 0, lastCommitted: "", neutralSince: null };
}

/** A frame with no sign (or no hand). */
export function holdNeutral(g, now) {
  if (!g.neutralSince) g.neutralSince = now;
  if (now - g.neutralSince > NEUTRAL_RESET_MS) g.lastCommitted = "";
  g.currentLabel = null;
  g.holdStart = 0;
}

/**
 * A frame showing `key`. Returns hold progress (0-1) and whether to commit
 * now. Motion signs (`instant`) are complete when recognised, so they skip the
 * hold and wait only for the cooldown.
 */
export function holdUpdate(g, key, now, holdMs, { instant = false } = {}) {
  g.neutralSince = null;
  if (instant) return { progress: 1, commit: now >= g.cooldownUntil };

  if (key !== g.currentLabel) {
    g.currentLabel = key;
    g.holdStart = now;
  }
  const progress = Math.min(1, (now - g.holdStart) / holdMs);
  const commit = progress >= 1 && now >= g.cooldownUntil && key !== g.lastCommitted;
  if (commit) g.holdStart = now;
  return { progress, commit };
}

/** Record a typed sign: start the cooldown and block an immediate repeat. */
export function markCommitted(g, key, now) {
  g.cooldownUntil = now + COOLDOWN_MS;
  g.lastCommitted = key;
  g.currentLabel = null;
}

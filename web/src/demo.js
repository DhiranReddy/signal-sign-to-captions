/**
 * "Try without a camera": real hand poses (web/src/demo-data.js) animated at
 * 30 fps and fed to the same step() the camera uses, so the recognizer, hold
 * timer, autocorrect and captions all run for real. Pure, so
 * web/test/demo.test.mjs can replay it.
 */

export const DEMO_FPS = 30;
const SIGN_MS = 700;   // each letter held
const MOVE_MS = 200;   // blend into the next letter
const BOUNCE_MS = 250; // hand dips out between double letters ("LL")
const DROP_MS = 1300;  // hand down between words: long enough to auto-space

/**
 * @returns {Array<Array<{x:number,y:number,z:number}>|null>} one entry per
 *   frame: 21 landmarks, or null for no hand in view.
 */
export function demoFrames(text, poses) {
  const frames = [];
  const n = (ms) => Math.round((ms * DEMO_FPS) / 1000);
  const sway = (pose, f) => {
    // A gentle drift so the hand looks held, not pasted.
    const dx = Math.sin(f / 9) * 0.004;
    const dy = Math.cos(f / 13) * 0.003;
    return pose.map(([x, y]) => ({ x: x + dx, y: y + dy, z: 0 }));
  };
  const hold = (pose, ms) => {
    for (let i = 0; i < n(ms); i += 1) frames.push(sway(pose, frames.length));
  };
  const gap = (ms) => {
    for (let i = 0; i < n(ms); i += 1) frames.push(null);
  };

  gap(400);
  for (const word of text.split(" ")) {
    let prev = null;
    for (const letter of word) {
      const pose = poses[letter];
      if (prev === pose) gap(BOUNCE_MS);
      else if (prev) {
        const steps = n(MOVE_MS);
        for (let s = 1; s <= steps; s += 1) {
          const a = s / (steps + 1);
          hold(prev.map(([x, y], i) => [x * (1 - a) + pose[i][0] * a, y * (1 - a) + pose[i][1] * a]), 1000 / DEMO_FPS);
        }
      }
      hold(pose, SIGN_MS);
      prev = pose;
    }
    gap(DROP_MS);
  }
  return frames;
}

/**
 * Landmark -> feature vector, ported from src/landmark_features.py.
 *
 * The layout must stay byte-for-byte compatible with the Python trainer or the
 * exported weights are meaningless: 42 wrist-centred x,y coordinates followed
 * by 10 pairwise fingertip distances.
 *
 * z is deliberately ignored. MediaPipe reports it in normalized units while
 * x/y are scaled to pixels, so z/palm drifted with camera resolution and the
 * model could not rely on it (see src/landmark_features.py).
 */

const WRIST = 0;
const MIDDLE_MCP = 9;
const TIP_INDICES = [4, 8, 12, 16, 20];

export const FEATURE_LENGTH = 52;

/**
 * MediaPipe Tasks (this app's detector) labels handedness the opposite way to
 * the legacy MediaPipe Hands API that labelled every training sample: 0 of 61
 * test photos agreed, in JS and in Python alike. Every model, rule and stored
 * sample here uses the legacy convention, so detector output is flipped once,
 * at the boundary. Feeding the raw label mirrored every hand: the model fell
 * from 93% to 18% on held-out photos.
 *
 * @param {string|undefined} categoryName as reported by HandLandmarker
 * @param {"Left"|"Right"} fallback used when the detector gives no label
 */
export function fromTasksHandedness(categoryName, fallback) {
  if (categoryName === "Left") return "Right";
  if (categoryName === "Right") return "Left";
  return fallback;
}

/**
 * @param {Array<{x:number,y:number,z?:number}>} landmarks 21 normalized landmarks
 * @param {string} handedness "Left" or "Right"
 * @param {number} width  frame width in pixels
 * @param {number} height frame height in pixels
 * @returns {Float32Array} length-52 feature vector
 */
export function landmarksToFeatures(landmarks, handedness, width, height) {
  const wx = landmarks[WRIST].x * width;
  const wy = landmarks[WRIST].y * height;
  const dx = landmarks[MIDDLE_MCP].x * width - wx;
  const dy = landmarks[MIDDLE_MCP].y * height - wy;
  let palm = Math.sqrt(dx * dx + dy * dy);
  if (palm < 1e-6) palm = 1.0;

  const mirror = handedness === "Left" ? -1 : 1;

  const out = new Float32Array(FEATURE_LENGTH);
  for (let i = 0; i < 21; i += 1) {
    out[i * 2] = ((landmarks[i].x * width - wx) / palm) * mirror;
    out[i * 2 + 1] = (landmarks[i].y * height - wy) / palm;
  }

  let cursor = 42;
  for (let i = 0; i < TIP_INDICES.length; i += 1) {
    for (let j = i + 1; j < TIP_INDICES.length; j += 1) {
      const ex = out[TIP_INDICES[i] * 2] - out[TIP_INDICES[j] * 2];
      const ey = out[TIP_INDICES[i] * 2 + 1] - out[TIP_INDICES[j] * 2 + 1];
      out[cursor] = Math.sqrt(ex * ex + ey * ey);
      cursor += 1;
    }
  }

  return out;
}

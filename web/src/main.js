/**
 * Signal — browser entry point.
 *
 * Pipeline: getUserMedia -> MediaPipe HandLandmarker (WASM) -> feature vector
 * -> exported MLP -> hold/commit state machine -> captions, speech, and the
 * presenter window. Every stage runs in the tab; no frame leaves the device.
 */


import {
  GestureClassifier,
  labelToText,
  registerDisplayNames,
  categoryFor,
  MODE_ALL,
  MODE_WORDS,
  MODE_LETTERS,
} from "./classifier.js?v=20";
import { SpellCorrector, WordProcessor } from "./words.js?v=20";
import { Speaker } from "./speech.js?v=20";
import {
  groupLabels, shapeFor, MOTION_LETTERS, DYNAMIC_SIGNS, TWO_HAND_SIGNS, CONFUSABLE, VOCABULARY, PHRASE_REASONS,
} from "./guide.js?v=20";
import { renderHand, hasDiagram, COLLISIONS } from "./handshape.js?v=20";
import { Calibration, MIN_SAMPLES } from "./calibration.js?v=20";
import { Recognizer } from "./recognizer.js?v=20";
import { SequenceClassifier } from "./sequence.js?v=20";
import { sfx } from "./audio.js?v=20";
import {
  CMD_BACK,
  CMD_CLEAR,
  CMD_SPACE,
  CMD_SPEAK,
  detectStudioCommand,
} from "./commands.js?v=20";
import { coachFeedback, PracticeSession } from "./practice.js?v=20";

const TASKS_VERSION = "0.10.18";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}`;

/**
 * Prefer the vendored runtime when tools/vendor_runtime.py has been run, so a
 * cold load does not depend on two third-party hosts. Falls back to the CDN so
 * a fresh clone still works without the vendoring step.
 */
async function resolveRuntime() {
  try {
    const probe = await fetch("./vendor/manifest.json", { method: "GET" });
    if (probe.ok) {
      const bundleProbe = await fetch("./vendor/tasks-vision/vision_bundle.mjs", { method: "HEAD" });
      if (bundleProbe.ok) {
        const module = await import("../vendor/tasks-vision/vision_bundle.mjs");
        return {
          module,
          wasmBase: "./vendor/tasks-vision/wasm",
          task: "./vendor/hand_landmarker.task",
          source: "vendored",
        };
      }
    }
  } catch {
    /* Not vendored, or unreadable — fall through to the CDN. */
  }
  return {
    module: await import(`${CDN}/vision_bundle.mjs`),
    wasmBase: `${CDN}/wasm`,
    task:
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/" +
      "hand_landmarker/float16/1/hand_landmarker.task",
    source: "cdn",
  };
}

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/** Bump when the exported model changes, so browsers refetch it. */
const ASSET_VERSION = "3";
const CHANNEL = "signal-captions";
const HOLD_CIRCUMFERENCE = 128.8;
const STORAGE_KEY = "signal.settings.v1";
const COOLDOWN_MS = 600;

const MODE_HINTS = {
  [MODE_ALL]: "Everything at once. Switch to Letters when fingerspelling a name.",
  [MODE_WORDS]: "Only whole words and phrases — fastest for conversation.",
  [MODE_LETTERS]: "Only A–Z and 0–9. Best accuracy for spelling out names.",
};
const MODE_PILLS = {
  [MODE_ALL]: "All gestures",
  [MODE_WORDS]: "Words only",
  [MODE_LETTERS]: "Letters only",
};
const MODE_ORDER = [MODE_ALL, MODE_WORDS, MODE_LETTERS];

const el = (id) => document.getElementById(id);
const dom = Object.fromEntries(
  [
    "viewport", "video", "overlay", "onboard", "onboard-note", "start-btn",
    "hud", "fps-pill", "mode-pill", "readout", "readout-label", "readout-pct",
    "readout-meter", "readout-meta", "readout-source", "readout-alt",
    "hold", "hold-fill", "hold-text",
    "caption", "suggestions", "caption-sub", "correction", "speak-all-btn",
    "history", "download-btn", "export-format", "session-stats",
    "mode-hint", "model-toggle", "hold-range", "hold-out", "pause-range", "pause-out",
    "speak-toggle", "voice-fields", "voice-select", "rate-range", "rate-out",
    "voice-test-btn", "pitch-range", "pitch-out",
    "voice-hint",
    "space-btn", "undo-btn", "back-btn", "copy-btn", "clear-btn", "present-btn",
    "camera-field", "camera-select", "camera-toggle-btn", "skeleton-toggle", "mirror-toggle",
    "status-model", "status-labels", "status-camera",
    "guide-btn", "guide-dialog", "guide-close", "guide-search", "guide-groups",
    "calib-select", "calib-record", "calib-forget", "calib-delete-custom",
    "calib-status", "calib-meter", "calib-progress", "calib-hint", "calib-summary",
    "calib-export", "calib-import", "calib-file",
    "custom-phrase-input", "custom-phrase-add", "shortcut-presets",
    "coach-summary", "coach-deck", "coach-toggle", "coach-skip", "coach-card",
    "coach-target", "coach-howto", "coach-diagram", "coach-feedback", "coach-teach-btn",
    "framing-pill", "hands-pill", "sfx-toggle", "commands-toggle", "theme-toggle-btn",
    "toast",
  ].map((id) => [id.replace(/-([a-z])/g, (_, c) => c.toUpperCase()), el(id)]),
);

/* ------------------------------------------------------------- settings */

const defaults = {
  theme: "dark",
  mode: MODE_ALL,
  holdMs: 330,
  pauseMs: 730,
  speak: false,
  sfx: true,
  commands: true,
  voiceURI: null,
  rate: 1,
  pitch: 1,
  skeleton: true,
  mirror: true,
  cameraId: null,
  useModel: true,
};

function loadSettings() {
  try {
    return { ...defaults, ...JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") };
  } catch {
    return { ...defaults };
  }
}

function saveSettings() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    /* Private browsing or blocked storage — preferences just won't persist. */
  }
}

const settings = loadSettings();

const state = {
  landmarker: null,
  classifier: null,
  recognizer: null,
  words: null,
  speaker: new Speaker(),
  stream: null,
  running: false,
  currentLabel: null,
  holdStart: 0,
  cooldownUntil: 0,
  lastCommitted: "",
  lastVideoTime: -1,
  frameTimes: [],
  channel: null,
  presenter: null,
  entries: [],
  sessionStartTime: null,
  calibration: new Calibration(),
  practice: new PracticeSession(),
  practicing: false,
  coachLockUntil: 0,
  coachTimer: null,
  recording: null,
  neutralSince: null,
  cmdCurrent: null,
  cmdHoldStart: 0,
  cmdCooldownUntil: 0,
};

const RECORD_TARGET = 15;
/** Space samples out so a burst of near-identical frames is not recorded. */
const RECORD_INTERVAL_MS = 120;

/* -------------------------------------------------------------- helpers */

let toastTimer = null;
function toast(message) {
  dom.toast.textContent = message;
  dom.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    dom.toast.hidden = true;
  }, 2400);
}

function setStatus(node, text, kind = "") {
  node.textContent = text;
  node.className = kind;
}

function applyTheme(theme) {
  const next = theme === "light" ? "light" : "dark";
  settings.theme = next;
  document.documentElement.dataset.theme = next;
  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) metaTheme.setAttribute("content", next === "light" ? "#f4f7f9" : "#03080b");
  if (dom.themeToggleBtn) {
    const isLight = next === "light";
    dom.themeToggleBtn.textContent = isLight ? "Obsidian mode" : "Light mode";
    dom.themeToggleBtn.setAttribute("aria-pressed", String(isLight));
    dom.themeToggleBtn.setAttribute(
      "aria-label",
      isLight ? "Switch to obsidian dark theme" : "Switch to light theme",
    );
  }
}

function activateTab(tabName) {
  const tabs = document.querySelectorAll(".dock-tab");
  const panels = document.querySelectorAll(".dock-panel");
  tabs.forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("on", active);
    btn.setAttribute("aria-selected", String(active));
    btn.tabIndex = active ? 0 : -1;
  });
  panels.forEach((panel) => {
    panel.hidden = panel.id !== `panel-${tabName}`;
  });
}

/* ----------------------------------------------------------- load model */

async function loadAssets() {
  setStatus(dom.statusModel, "loading…");
  const runtime = await resolveRuntime();
  const { FilesetResolver, HandLandmarker } = runtime.module;

  const [vision, classifier, corrector, sequence] = await Promise.all([
    FilesetResolver.forVisionTasks(runtime.wasmBase),
    GestureClassifier.load(`./public/model/gesture_mlp.json?v=${ASSET_VERSION}`),
    SpellCorrector.load(`./public/model/words.json?v=${ASSET_VERSION}`),
    SequenceClassifier.load(`./public/model/sequence_mlp.json?v=${ASSET_VERSION}`).catch(
      () => new SequenceClassifier(),
    ),
  ]);
  state.runtimeSource = runtime.source;

  state.landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: runtime.task, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.7,
    minTrackingConfidence: 0.6,
  });

  state.classifier = classifier;
  state.recognizer = new Recognizer({
    classifier,
    calibration: state.calibration,
    motion: sequence,
  });
  state.recognizer.useModel = settings.useModel;
  state.recognizer.setMode(settings.mode);
  state.words = new WordProcessor(corrector, { pauseMs: settings.pauseMs });

  setStatus(
    dom.statusModel,
    runtime.source === "vendored" ? "ready (vendored)" : "ready (cdn)",
    "ok",
  );
  syncVocabularyUI();
  render();
}

function fullVocabulary() {
  return [...VOCABULARY, ...state.calibration.customLabels()];
}

function syncVocabularyUI(selectedLabel = null) {
  registerDisplayNames(state.calibration.displayNames);
  const customCount = state.calibration.customLabels().length;
  setStatus(
    dom.statusLabels,
    customCount ? `${VOCABULARY.length} + ${customCount} custom` : `${VOCABULARY.length} gestures`,
  );
  const vocab = fullVocabulary();
  buildGuide(vocab);
  buildCalibrationPicker(vocab, selectedLabel);
}

/* ---------------------------------------------------------------- guide */

let guideGroups = [];

function buildGuide(labels) {
  guideGroups = groupLabels(labels).map((group) => ({
    title: group.title,
    items: group.items.map((label) => ({
      label,
      text: labelToText(label),
      shape: shapeFor(label) || (state.calibration.isCustom(label) ? "Custom call shortcut — personalized hand pose" : null),
      motion: MOTION_LETTERS.has(label) || DYNAMIC_SIGNS.has(label),
      twoHands: TWO_HAND_SIGNS.has(label),
      confusable: CONFUSABLE.has(label),
      reason: PHRASE_REASONS[label] || null,
    })),
  }));
  renderGuide(dom.guideSearch?.value || "");
}

function flagEl(text, title) {
  const flag = document.createElement("span");
  flag.className = "guide-flag";
  flag.textContent = text;
  flag.title = title;
  return flag;
}

/**
 * One guide entry: a button that expands to show how the shape is formed.
 * The diagram is built on first open so the dialog does not construct 36 SVGs
 * before anyone asks for one.
 */
function guideRow(item) {
  const row = document.createElement("div");
  row.className = "guide-item";

  const button = document.createElement("button");
  button.type = "button";
  button.className = "guide-trigger";
  button.setAttribute("aria-expanded", "false");

  const key = document.createElement("span");
  key.className = "guide-key";
  key.textContent = item.label.length === 1 ? item.label : item.text;

  const desc = document.createElement("span");
  desc.className = "guide-desc";
  desc.textContent = item.shape || item.text;
  if (item.twoHands) {
    desc.append(flagEl("2-hand", "Uses both hands moving together — tracked by the Sequence NN."));
  }
  if (item.motion) {
    desc.append(flagEl("motion", "Needs movement — held still it reads as another sign."));
  }
  if (item.confusable) {
    desc.append(flagEl("similar", "Differs from a nearby gesture by one finger."));
  }

  const chevron = document.createElement("span");
  chevron.className = "guide-chevron";
  chevron.setAttribute("aria-hidden", "true");
  chevron.textContent = "›";

  button.append(key, desc, chevron);

  const panel = document.createElement("div");
  panel.className = "guide-detail";
  panel.hidden = true;

  let built = false;
  button.addEventListener("click", () => {
    const open = !panel.hidden;
    // Accordion: only one entry expanded at a time keeps the dialog scannable.
    for (const other of dom.guideGroups.querySelectorAll(".guide-detail")) {
      other.hidden = true;
    }
    for (const other of dom.guideGroups.querySelectorAll(".guide-trigger")) {
      other.setAttribute("aria-expanded", "false");
      other.classList.remove("open");
    }
    if (open) return;

    if (!built) {
      buildGuideDetail(panel, item);
      built = true;
    }
    panel.hidden = false;
    button.setAttribute("aria-expanded", "true");
    button.classList.add("open");
    panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
  });

  row.append(button, panel);
  return row;
}

function buildGuideDetail(panel, item) {
  const diagram = document.createElement("div");
  diagram.className = "hand-figure";
  const svg = hasDiagram(item.label) ? renderHand(item.label) : null;
  if (svg) {
    diagram.append(svg);
  } else {
    const fallback = document.createElement("span");
    fallback.className = "hand-missing";
    fallback.textContent = "No diagram for this phrase yet";
    diagram.append(fallback);
  }

  const body = document.createElement("div");
  body.className = "hand-body";

  const how = document.createElement("p");
  how.className = "hand-how";
  how.textContent = item.shape || item.text;
  body.append(how);

  if (item.reason) {
    const why = document.createElement("p");
    why.className = "hand-why";
    why.textContent = item.reason;
    body.append(why);
  }

  const steps = document.createElement("ol");
  steps.className = "hand-steps";
  for (const line of [
    `Face your palm to the camera and form the shape above.`,
    `Hold steady until the ring around the gesture closes.`,
    item.label.length === 1
      ? `It joins the current word; pause to commit and auto-correct it.`
      : `It is written as a whole phrase straight away.`,
  ]) {
    const li = document.createElement("li");
    li.textContent = line;
    steps.append(li);
  }
  body.append(steps);

  if (item.motion) {
    body.append(
      calloutEl(
        "Motion sign",
        `${item.text} is drawn in the air — motion tracking detects the trajectory automatically after ~0.5s.`,
      ),
    );
  }

  const clash = COLLISIONS[item.label];
  if (clash) {
    body.append(
      calloutEl(
        `Looks like ${clash.with.join(", ")}`,
        `${clash.why} Switch the recognition mode to Letters or Words to rule out
         the other category.`,
      ),
    );
  }

  const teachBtn = document.createElement("button");
  teachBtn.type = "button";
  teachBtn.className = "btn btn-quiet btn-sm";
  teachBtn.style.marginTop = "10px";
  teachBtn.textContent = `Teach your hand “${item.text}”`;
  teachBtn.addEventListener("click", () => {
    activateTab("teach");
    dom.calibSelect.value = item.label;
    refreshCalibrationUI();
    dom.guideDialog.close();
    dom.calibSelect.scrollIntoView({ block: "center", behavior: "smooth" });
    dom.calibSelect.focus();
    toast(state.running ? `Selected ${item.text} — click Record when ready` : `Selected ${item.text} — enable camera to record`);
  });
  body.append(teachBtn);

  panel.append(diagram, body);
}

function calloutEl(title, text) {
  const box = document.createElement("div");
  box.className = "hand-callout";
  const strong = document.createElement("strong");
  strong.textContent = title;
  const span = document.createElement("span");
  span.textContent = text.replace(/\s+/g, " ").trim();
  box.append(strong, span);
  return box;
}

function renderGuide(query) {
  const q = query.trim().toLowerCase();
  dom.guideGroups.replaceChildren();
  let shown = 0;

  for (const group of guideGroups) {
    const items = group.items.filter(
      (item) =>
        !q ||
        item.label.toLowerCase().includes(q) ||
        item.text.toLowerCase().includes(q) ||
        (item.shape && item.shape.toLowerCase().includes(q)),
    );
    if (!items.length) continue;
    shown += items.length;

    const section = document.createElement("section");
    section.className = "guide-group";
    const heading = document.createElement("h3");
    heading.textContent = `${group.title} · ${items.length}`;
    const list = document.createElement("div");
    list.className = "guide-list";

    for (const item of items) {
      list.append(guideRow(item));
    }
    section.append(heading, list);
    dom.guideGroups.append(section);
  }

  if (!shown) {
    const empty = document.createElement("p");
    empty.className = "guide-none";
    empty.textContent = `Nothing matches “${query}”.`;
    dom.guideGroups.append(empty);
  }
}

/* --------------------------------------------------------------- camera */

async function listCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    if (cams.length < 2) {
      dom.cameraField.hidden = true;
      return;
    }
    dom.cameraSelect.replaceChildren();
    cams.forEach((cam, i) => {
      const option = document.createElement("option");
      option.value = cam.deviceId;
      option.textContent = cam.label || `Camera ${i + 1}`;
      dom.cameraSelect.append(option);
    });
    if (settings.cameraId) dom.cameraSelect.value = settings.cameraId;
    dom.cameraField.hidden = false;
  } catch {
    dom.cameraField.hidden = true;
  }
}

async function startCamera() {
  dom.startBtn.disabled = true;
  dom.startBtn.textContent = "Starting…";

  try {
    if (!state.landmarker) await loadAssets();

    state.stream?.getTracks().forEach((t) => t.stop());
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: settings.cameraId
        ? { deviceId: { exact: settings.cameraId } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });

    dom.video.srcObject = state.stream;
    await dom.video.play();
    dom.overlay.width = dom.video.videoWidth;
    dom.overlay.height = dom.video.videoHeight;

    dom.viewport.classList.add("live");
    dom.hud.hidden = false;
    dom.readout.hidden = false;
    setStatus(dom.statusCamera, "live", "ok");
    if (dom.cameraToggleBtn) {
      dom.cameraToggleBtn.hidden = false;
      dom.cameraToggleBtn.textContent = "Pause camera";
    }
    listCameras();
    refreshCalibrationUI();

    if (!state.running) {
      state.running = true;
      requestAnimationFrame(loop);
    }
  } catch (error) {
    dom.startBtn.disabled = false;
    dom.startBtn.textContent = "Enable camera";
    dom.onboardNote.textContent =
      error?.name === "NotAllowedError"
        ? "Camera permission was denied. Allow it in your browser's site settings, then try again."
        : `Could not start the camera: ${error.message}`;
    setStatus(dom.statusCamera, "unavailable", "bad");
  }
}

function stopCamera() {
  state.running = false;
  if (state.recording) stopRecording();
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  dom.video.srcObject = null;
  dom.overlay.getContext("2d")?.clearRect(0, 0, dom.overlay.width, dom.overlay.height);

  dom.viewport.classList.remove("live");
  dom.hud.hidden = true;
  dom.readout.hidden = true;
  dom.hold.hidden = true;
  if (dom.framingPill) dom.framingPill.hidden = true;
  dom.startBtn.disabled = false;
  dom.startBtn.textContent = "Resume camera";
  setStatus(dom.statusCamera, "paused");
  if (dom.cameraToggleBtn) dom.cameraToggleBtn.textContent = "Resume camera";
  state.recognizer?.reset();
  refreshCalibrationUI();
}

/* ------------------------------------------------------------ draw/loop */

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

function checkHandFraming(landmarks) {
  if (!landmarks || !landmarks.length) {
    if (dom.framingPill) dom.framingPill.hidden = true;
    return;
  }
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const pt of landmarks) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  const spanX = maxX - minX;
  const spanY = maxY - minY;

  if (dom.framingPill) {
    if (minX < 0.04 || maxX > 0.96 || minY < 0.04 || maxY > 0.96) {
      dom.framingPill.hidden = false;
      dom.framingPill.textContent = "Hand near edge";
      dom.framingPill.className = "pill pill-warning";
    } else if (spanX < 0.13 && spanY < 0.13) {
      dom.framingPill.hidden = false;
      dom.framingPill.textContent = "Move closer";
      dom.framingPill.className = "pill pill-guide";
    } else if (spanX > 0.82 || spanY > 0.82) {
      dom.framingPill.hidden = false;
      dom.framingPill.textContent = "Move back";
      dom.framingPill.className = "pill pill-warning";
    } else {
      dom.framingPill.hidden = true;
    }
  }
}

function drawSkeleton(ctx, landmarks, w, h, isPrimary = true) {
  ctx.save();
  ctx.lineWidth = Math.max(isPrimary ? 2.5 : 1.8, w / (isPrimary ? 320 : 420));
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = isPrimary ? "rgba(169, 197, 219, 0.88)" : "rgba(169, 197, 219, 0.36)";

  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
    ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
  }
  ctx.stroke();

  const r = Math.max(isPrimary ? 2.8 : 2.2, w / (isPrimary ? 260 : 320));
  for (let i = 0; i < landmarks.length; i += 1) {
    const point = landmarks[i];
    const px = point.x * w;
    const py = point.y * h;
    const isTip = FINGERTIP_INDICES.has(i);

    ctx.beginPath();
    ctx.arc(px, py, isTip ? r * 1.3 : r, 0, Math.PI * 2);
    ctx.fillStyle = isTip
      ? (isPrimary ? "rgba(214, 255, 172, 0.98)" : "rgba(227, 245, 255, 0.52)")
      : (isPrimary ? "rgba(227, 245, 255, 0.94)" : "rgba(227, 245, 255, 0.42)");
    ctx.fill();

    if (isTip && isPrimary) {
      ctx.beginPath();
      ctx.arc(px, py, r * 1.8, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(125, 211, 252, 0.72)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  ctx.restore();
}

function selectHands(result) {
  const hands = result.landmarks || [];
  if (!hands.length) {
    return { idx: -1, secondIdx: -1, landmarks: null, secondaryLandmarks: null, handedness: "Right", count: 0 };
  }
  let bestIdx = 0;
  let bestSpan = -1;
  for (let i = 0; i < hands.length; i += 1) {
    const lm = hands[i];
    const span = Math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y);
    if (span > bestSpan) {
      bestSpan = span;
      bestIdx = i;
    }
  }
  let secondIdx = -1;
  let secondSpan = -1;
  for (let i = 0; i < hands.length; i += 1) {
    if (i === bestIdx) continue;
    const lm = hands[i];
    const span = Math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y);
    if (span > secondSpan) {
      secondSpan = span;
      secondIdx = i;
    }
  }
  return {
    idx: bestIdx,
    secondIdx,
    landmarks: hands[bestIdx],
    secondaryLandmarks: secondIdx >= 0 ? hands[secondIdx] : null,
    handedness: result.handednesses?.[bestIdx]?.[0]?.categoryName || "Right",
    secondaryHandedness:
      secondIdx >= 0 ? (result.handednesses?.[secondIdx]?.[0]?.categoryName || "Left") : "Left",
    count: hands.length,
  };
}

function loop() {
  if (!state.running) return;
  const now = performance.now();
  const { video, overlay } = dom;

  if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;

    state.frameTimes.push(now);
    while (state.frameTimes.length && now - state.frameTimes[0] > 1000) {
      state.frameTimes.shift();
    }
    dom.fpsPill.textContent = `${state.frameTimes.length} fps`;

    const result = state.landmarker.detectForVideo(video, now);
    const {
      idx, landmarks, secondaryLandmarks, handedness, secondaryHandedness, count,
    } = selectHands(result);
    if (dom.handsPill) {
      dom.handsPill.hidden = count < 2;
      if (count >= 2) dom.handsPill.textContent = "2 hands active";
    }

    checkHandFraming(landmarks);

    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (settings.skeleton && result.landmarks?.length) {
      result.landmarks.forEach((lm, handIdx) => {
        drawSkeleton(ctx, lm, overlay.width, overlay.height, handIdx === idx);
      });
    }

    step(landmarks, handedness, now, secondaryLandmarks, secondaryHandedness);
  }

  requestAnimationFrame(loop);
}

function clearSessionTranscript() {
  state.words?.clear();
  state.lastCommitted = "";
  state.entries = [];
  state.sessionStartTime = null;
  updateSessionStats();
  dom.history.replaceChildren(emptyHistoryRow());
  sfx.playClear();
  render();
}

function executeStudioCommand(command) {
  const { words } = state;
  if (!words) return;

  if (command === CMD_SPACE) {
    words.addSpace();
    state.lastCommitted = "";
    sfx.playLock();
    toast("Command: Space inserted");
  } else if (command === CMD_BACK) {
    if (words.buffer) {
      words.backspace();
      toast("Command: Backspace");
    } else if (words.undo()) {
      state.lastCommitted = "";
      toast("Command: Undid last word");
    } else if (words.transcript) {
      words.backspace();
      toast("Command: Backspace");
    }
    sfx.playLock();
  } else if (command === CMD_SPEAK) {
    const text = transcriptText();
    if (text) {
      state.speaker.say(text);
      sfx.playLock();
      toast("Command: Reading transcript aloud");
    } else {
      toast("Transcript empty");
    }
  } else if (command === CMD_CLEAR) {
    clearSessionTranscript();
    toast("Command: Transcript cleared");
  }
}

/**
 * Check two-hand studio command gate before regular static typing so holding
 * an open-palm modifier enables Fist / Point / Thumbs-Up / Shaka commands.
 */
function processStudioCommandGate(landmarks, handedness, secondaryLandmarks, secondaryHandedness, now) {
  if (
    state.recording ||
    settings.commands === false ||
    !landmarks ||
    !secondaryLandmarks
  ) {
    state.cmdCurrent = null;
    state.cmdHoldStart = 0;
    dom.readout?.classList.remove("is-command");
    return false;
  }

  const w = dom.overlay.width;
  const h = dom.overlay.height;
  const pA = landmarks.map((p) => ({ x: p.x * w, y: p.y * h }));
  const pB = secondaryLandmarks.map((p) => ({ x: p.x * w, y: p.y * h }));
  const gate = detectStudioCommand(pA, handedness, pB, secondaryHandedness);

  if (!gate.armed) {
    state.cmdCurrent = null;
    state.cmdHoldStart = 0;
    dom.readout?.classList.remove("is-command");
    return false;
  }

  state.currentLabel = null;
  state.holdStart = 0;
  state.words?.clearPreview();
  if (dom.handsPill) dom.handsPill.textContent = "Command gate armed";
  dom.readout?.classList.add("is-command");

  if (!gate.command) {
    state.cmdCurrent = null;
    state.cmdHoldStart = 0;
    dom.readoutLabel.textContent = "Command gate armed";
    dom.readoutPct.textContent = "Ready";
    dom.readoutMeter.style.width = "100%";
    if (dom.readoutMeta) {
      dom.readoutMeta.hidden = false;
      dom.readoutSource.textContent = "Fist Back · 1 Space";
      dom.readoutAlt.textContent = "👍 Speak · 🤙 Clear";
    }
    dom.hold.hidden = true;
    render(now);
    return true;
  }

  if (gate.command !== state.cmdCurrent) {
    state.cmdCurrent = gate.command;
    state.cmdHoldStart = now;
  }

  const targetMs = settings.holdMs * gate.meta.holdMultiplier;
  const progress = Math.min(1, (now - state.cmdHoldStart) / targetMs);
  dom.readoutLabel.textContent = gate.meta.label;
  dom.readoutPct.textContent = `${Math.round(progress * 100)}%`;
  dom.readoutMeter.style.width = `${Math.round(progress * 100)}%`;
  if (dom.readoutMeta) {
    dom.readoutMeta.hidden = false;
    dom.readoutSource.textContent = "Studio command";
    dom.readoutAlt.textContent = gate.meta.hint;
  }
  dom.hold.hidden = false;
  dom.holdText.textContent = gate.meta.label.replace("Command: ", "");
  dom.holdFill.style.strokeDashoffset = String(HOLD_CIRCUMFERENCE * (1 - progress));

  if (progress >= 1 && now >= state.cmdCooldownUntil) {
    executeStudioCommand(gate.command);
    state.cmdCooldownUntil = now + 950;
    state.cmdHoldStart = now;
    dom.hold.hidden = true;
    state.recognizer?.reset();
  }

  render(now);
  return true;
}

/**
 * Hold/commit state machine. A gesture must stay stable for holdMs before it is
 * written, then the same gesture is suppressed for a cooldown so a resting hand
 * does not repeat it.
 */
function step(landmarks, handedness, now, secondaryLandmarks = null, secondaryHandedness = "Left") {
  if (processStudioCommandGate(landmarks, handedness, secondaryLandmarks, secondaryHandedness, now)) {
    return;
  }

  const { recognizer, words } = state;
  const { label, confidence, category, source, twoHands, runnerUp } = recognizer.recognize(
    landmarks,
    handedness,
    dom.overlay.width,
    dom.overlay.height,
    now,
    secondaryLandmarks,
  );

  if (landmarks && state.recording) {
    // Store pixel-space landmarks so a recording session is also a dataset.
    const pixels = landmarks.map((p) => ({
      x: p.x * dom.overlay.width,
      y: p.y * dom.overlay.height,
      z: p.z ?? 0,
    }));
    captureSample(pixels, handedness, now);
  }

  // Recording should not also be typing.
  if (state.recording) {
    dom.readoutLabel.textContent = `Recording ${labelToText(state.recording.label)}`;
    dom.readoutPct.textContent = `${state.recording.taken} / ${RECORD_TARGET}`;
    dom.readoutMeter.style.width = `${(state.recording.taken / RECORD_TARGET) * 100}%`;
    if (dom.readoutMeta) dom.readoutMeta.hidden = true;
    dom.hold.hidden = true;
    return;
  }

  if (state.practicing && now >= state.coachLockUntil) {
    updateLiveCoachCue(landmarks, handedness);
  }

  const text = labelToText(label);

  if (!label) {
    if (!state.neutralSince) state.neutralSince = now;
    // After ~150ms of neutral pose or no hand, allow the same letter to be signed again (e.g. double letters "LL")
    if (now - state.neutralSince > 150) {
      state.lastCommitted = "";
    }
    state.currentLabel = null;
    state.holdStart = 0;
    words.clearPreview();
    if (!state.practicing && words.onIdle(now)) {
      state.lastCommitted = "";
      commitFeedback(words.lastCommitted);
    }
    dom.readoutLabel.textContent = landmarks ? "Reading…" : "No hand detected";
    dom.readoutPct.textContent = "";
    dom.readoutMeter.style.width = "0%";
    if (dom.readoutMeta) dom.readoutMeta.hidden = true;
    dom.hold.hidden = true;
    render(now);
    return;
  }

  state.neutralSince = null;

  const SOURCE_NAMES = {
    you: state.calibration.mode === "softmax-nn" ? "Personal NN" : "Your calibration",
    model: "Neural MLP",
    "sequence-nn": twoHands ? "2-Hand Sequence NN" : "Sequence NN",
    motion: "Motion tracker",
    rules: "Shape rules",
  };
  dom.readoutLabel.textContent =
    source === "you" ? `${text} · yours` : text;
  dom.readoutPct.textContent = `${Math.round(confidence * 100)}%`;
  dom.readoutMeter.style.width = `${Math.round(confidence * 100)}%`;
  if (dom.readoutMeta) {
    dom.readoutMeta.hidden = false;
    dom.readoutSource.textContent = SOURCE_NAMES[source] || "";
    dom.readoutAlt.textContent =
      runnerUp && runnerUp.confidence >= 0.08
        ? `alt: ${labelToText(runnerUp.label)} ${Math.round(runnerUp.confidence * 100)}%`
        : "";
  }
  words.setPreview(text);

  if (source === "motion" || source === "sequence-nn") {
    if (now >= state.cooldownUntil) {
      commitRecognizedGesture(label, text, category, now);
    }
    render(now);
    return;
  }

  if (label !== state.currentLabel) {
    state.currentLabel = label;
    state.holdStart = now;
  }

  const progress = Math.min(1, (now - state.holdStart) / settings.holdMs);
  dom.hold.hidden = false;
  dom.holdText.textContent = text;
  dom.holdFill.style.strokeDashoffset = String(HOLD_CIRCUMFERENCE * (1 - progress));

  if (progress >= 1 && now >= state.cooldownUntil && text !== state.lastCommitted) {
    commitRecognizedGesture(label, text, category, now);
    state.holdStart = now;
  }

  render();
}

function commitRecognizedGesture(label, text, category, now) {
  state.cooldownUntil = now + COOLDOWN_MS;
  state.words?.clearPreview();
  dom.hold.hidden = true;

  if (state.practicing) {
    if (label === state.practice.currentTarget) {
      const hit = state.practice.recordHit(now);
      state.lastCommitted = text;
      state.coachLockUntil = now + 700;
      sfx.playCommit();
      if (dom.coachFeedback) {
        dom.coachFeedback.textContent = `Nice! Matched ${labelToText(hit.label)} in ${(hit.elapsedMs / 1000).toFixed(2)}s`;
        dom.coachFeedback.classList.add("aligned");
      }
      refreshCoachSummary();
      clearTimeout(state.coachTimer);
      state.coachTimer = setTimeout(() => {
        if (state.practicing) {
          state.practice.advance(performance.now());
          state.lastCommitted = "";
          refreshCoachUI();
        }
      }, 650);
    } else if (dom.coachFeedback && now >= state.coachLockUntil) {
      dom.coachFeedback.textContent = `Saw ${text} — adjust fingers for ${labelToText(state.practice.currentTarget)}.`;
      dom.coachFeedback.classList.remove("aligned");
    }
    return;
  }

  state.words.addGesture(text, category);
  state.lastCommitted = text;
  state.currentLabel = null;
  sfx.playLock();
  commitFeedback(state.words.lastCommitted);
}

function updateLiveCoachCue(landmarks, handedness) {
  if (!dom.coachFeedback) return;
  if (!landmarks) {
    dom.coachFeedback.textContent = "Show your hand clearly in front of the camera.";
    dom.coachFeedback.classList.remove("aligned");
    return;
  }
  const w = dom.overlay.width;
  const h = dom.overlay.height;
  const pixels = landmarks.map((p) => ({ x: p.x * w, y: p.y * h }));
  const { aligned, tips } = coachFeedback(state.practice.currentTarget, pixels, handedness);
  dom.coachFeedback.textContent = tips.join(" · ");
  dom.coachFeedback.classList.toggle("aligned", aligned);
}

function refreshCoachSummary() {
  if (!dom.coachSummary) return;
  const { streak, accuracyPct, sessionAttempts } = state.practice;
  dom.coachSummary.textContent = sessionAttempts
    ? `Streak ${streak} · ${accuracyPct}%`
    : `Streak ${streak}`;
}

function refreshCoachUI() {
  if (!dom.coachTarget) return;
  const target = state.practice.currentTarget;
  dom.coachTarget.textContent = target.length === 1 ? target : labelToText(target);
  if (dom.coachHowto) {
    dom.coachHowto.textContent = shapeFor(target) || `Sign “${labelToText(target)}” cleanly.`;
  }
  if (dom.coachDiagram) {
    dom.coachDiagram.replaceChildren();
    const svg = hasDiagram(target) ? renderHand(target) : null;
    if (svg) dom.coachDiagram.append(svg);
  }
  if (dom.coachToggle) {
    dom.coachToggle.textContent = state.practicing ? "Stop Practice" : "Start Practice";
    dom.coachToggle.classList.toggle("btn-primary", !state.practicing);
    dom.coachToggle.classList.toggle("btn-accent", state.practicing);
  }
  if (!state.practicing && dom.coachFeedback) {
    dom.coachFeedback.textContent = state.running
      ? "Click Start Practice to begin live finger coaching."
      : "Click Start Practice (turns on camera & live coaching).";
    dom.coachFeedback.classList.remove("aligned");
  }
  refreshCoachSummary();
}

/** Visual pulse, spoken word, and log entry for a newly committed word. */
function commitFeedback(word) {
  dom.viewport.classList.remove("committed");
  void dom.viewport.offsetWidth; // restart the animation
  dom.viewport.classList.add("committed");

  if (!word) return;
  sfx.playCommit();
  state.speaker.speak(word);
  addHistory(word);
}

function addHistory(word) {
  const time = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const timestampMs = Date.now();
  state.entries.push({ word, time, timestampMs });

  if (state.entries.length === 1) {
    dom.history.replaceChildren();
    state.sessionStartTime = timestampMs;
  }
  const li = document.createElement("li");
  const w = document.createElement("span");
  w.className = "history-word";
  w.textContent = word;
  const t = document.createElement("span");
  t.className = "history-time";
  t.textContent = time;
  li.append(w, t);
  dom.history.append(li);
  dom.history.scrollTop = dom.history.scrollHeight;
  updateSessionStats();
}

function updateSessionStats() {
  if (!dom.sessionStats) return;
  const count = state.entries.length;
  if (!count) {
    dom.sessionStats.textContent = "0 words";
    return;
  }
  const elapsedMinutes = (Date.now() - (state.sessionStartTime || Date.now())) / 60000;
  const wpm = elapsedMinutes > 0.08 ? Math.round(count / elapsedMinutes) : 0;
  dom.sessionStats.textContent =
    wpm > 0 ? `${count} ${count === 1 ? "word" : "words"} · ${wpm} wpm` : `${count} ${count === 1 ? "word" : "words"}`;
}

/* ---------------------------------------------------------- calibration */

function buildCalibrationPicker(labels, selectedLabel = null) {
  const previous = selectedLabel || dom.calibSelect.value;
  dom.calibSelect.replaceChildren();

  const customLabels = labels.filter((l) => state.calibration.isCustom(l));
  const builtinLabels = labels.filter((l) => !state.calibration.isCustom(l));
  const sections = [];
  if (customLabels.length) {
    sections.push({ title: "Custom shortcuts", items: customLabels });
  }
  sections.push(...groupLabels(builtinLabels));

  for (const section of sections) {
    const group = document.createElement("optgroup");
    group.label = section.title;
    for (const label of section.items) {
      const option = document.createElement("option");
      option.value = label;
      option.textContent = labelToText(label);
      group.append(option);
    }
    dom.calibSelect.append(group);
  }

  if (previous && labels.includes(previous)) {
    dom.calibSelect.value = previous;
  } else if (labels.length) {
    dom.calibSelect.value = labels[0];
  }
  refreshCalibrationUI();
}

function addCustomShortcut(rawText) {
  const result = state.calibration.createCustomPhrase(rawText);
  if (!result) {
    toast("Enter a phrase for your custom shortcut");
    dom.customPhraseInput?.focus();
    return;
  }
  syncVocabularyUI(result.label);
  if (dom.customPhraseInput) dom.customPhraseInput.value = "";
  if (state.running) {
    dom.calibRecord.focus();
    toast(
      result.created
        ? `Added “${result.text}” — click Record to bind a hand shape`
        : `Selected “${result.text}” — click Record to add samples`,
    );
  } else {
    toast(
      result.created
        ? `Added “${result.text}” — enable camera to record its hand shape`
        : `Selected “${result.text}”`,
    );
  }
}

function refreshCalibrationUI() {
  const { calibration } = state;
  const label = dom.calibSelect.value;
  const isCustom = calibration.isCustom(label);
  const count = label ? calibration.countFor(label) : 0;
  const trained = calibration.trainedLabels.length;
  const nnAcc = calibration.neuralAccuracy;

  dom.calibSummary.textContent = trained
    ? (nnAcc !== null
        ? `${trained} gestures · NN ${Math.round(nnAcc * 100)}%`
        : `${trained} gesture${trained === 1 ? "" : "s"} tuned`)
    : "not calibrated";

  dom.calibForget.disabled = count === 0 || Boolean(state.recording);
  dom.calibExport.disabled = calibration.total === 0;
  dom.calibRecord.disabled = !state.running || Boolean(state.recording);
  if (dom.calibDeleteCustom) {
    dom.calibDeleteCustom.hidden = !isCustom || Boolean(state.recording);
  }

  for (const option of dom.calibSelect.options) {
    const n = calibration.countFor(option.value);
    const base = labelToText(option.value);
    option.textContent = n ? `${base} — ${n} sample${n === 1 ? "" : "s"}` : base;
  }
  dom.calibSelect.value = label;

  if (state.recording) return;

  if (!state.running) {
    dom.calibHint.textContent = isCustom
      ? "Custom shortcut ready — enable camera to record its hand shape."
      : "Enable the camera to record samples.";
  } else if (!count) {
    dom.calibHint.textContent = isCustom
      ? `Hold any distinct hand shape for “${labelToText(label)}” and record ${RECORD_TARGET} samples.`
      : `No samples yet. Hold the shape and record ${RECORD_TARGET} of them.`;
  } else if (count < MIN_SAMPLES) {
    dom.calibHint.textContent =
      `${count} recorded — ${MIN_SAMPLES - count} more before it is used.`;
  } else {
    dom.calibHint.textContent = `${count} samples — your version is matched first.`;
  }
}

function startRecording() {
  if (!state.running || state.recording) return;
  const label = dom.calibSelect.value;
  if (!label) return;

  state.recording = { label, taken: 0, lastAt: 0, failed: false };
  dom.calibStatus.hidden = false;
  dom.calibRecord.disabled = true;
  dom.calibForget.disabled = true;
  dom.calibHint.textContent =
    `Hold ${labelToText(label)} steady, moving your hand slightly between samples.`;
  updateRecordingMeter();
}

function captureSample(pixels, handedness, now) {
  const rec = state.recording;
  if (!rec || now - rec.lastAt < RECORD_INTERVAL_MS) return;

  rec.lastAt = now;
  if (!state.calibration.add(rec.label, pixels, handedness)) rec.failed = true;
  rec.taken += 1;
  updateRecordingMeter();

  if (rec.taken >= RECORD_TARGET) stopRecording();
}

function updateRecordingMeter() {
  const rec = state.recording;
  if (!rec) return;
  dom.calibProgress.textContent = `${rec.taken} / ${RECORD_TARGET}`;
  dom.calibMeter.style.width = `${(rec.taken / RECORD_TARGET) * 100}%`;
}

function stopRecording() {
  const rec = state.recording;
  state.recording = null;
  dom.calibStatus.hidden = true;
  state.recognizer?.reset();
  refreshCalibrationUI();

  if (!rec) return;
  toast(
    rec.failed
      ? "Storage full — some samples were not saved"
      : `Recorded ${rec.taken} samples for ${labelToText(rec.label)}`,
  );
}

/* --------------------------------------------------------------- render */

function render(now = performance.now()) {
  const words = state.words;
  if (!words) return;

  const committed = words.transcript;
  const buffer = words.buffer;

  dom.caption.replaceChildren();
  if (!committed && !buffer) {
    const empty = document.createElement("span");
    empty.className = "caption-empty";
    empty.textContent = "Your signed words appear here…";
    dom.caption.append(empty);
  } else {
    if (committed) dom.caption.append(document.createTextNode(committed));
    if (buffer) {
      if (committed && !committed.endsWith(" ")) {
        dom.caption.append(document.createTextNode(" "));
      }
      const span = document.createElement("span");
      span.className = "caption-live";
      span.textContent = buffer;
      dom.caption.append(span);
    }
  }

  let subText = "\u00a0";
  if (words.preview) {
    subText = `Holding “${words.preview}”`;
  } else if (words.buffer && words.idleSince !== null) {
    const remSec = Math.max(0, (words.pauseMs - (now - words.idleSince)) / 1000);
    subText = `Committing “${words.buffer}” in ${remSec.toFixed(1)}s…`;
  }
  dom.captionSub.textContent = subText;
  dom.correction.textContent = words.lastCorrection
    ? `corrected → ${words.lastCorrection}`
    : "";
  dom.undoBtn.disabled = !words.canUndo;

  if (dom.suggestions) {
    const hints = words.suggestions;
    dom.suggestions.replaceChildren();
    if (hints.length) {
      dom.suggestions.hidden = false;
      hints.forEach((word, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "suggestion-chip";
        const kbd = document.createElement("kbd");
        kbd.textContent = String(idx + 1);
        chip.append(kbd, document.createTextNode(word));
        chip.addEventListener("click", () => acceptSuggestion(word));
        dom.suggestions.append(chip);
      });
    } else {
      dom.suggestions.hidden = true;
    }
  }

  state.channel?.postMessage({ text: committed, live: buffer });
}

function acceptSuggestion(word) {
  if (!state.words?.completeBuffer(word)) return;
  state.lastCommitted = "";
  sfx.playLock();
  commitFeedback(state.words.lastCommitted);
  render();
}

/* ------------------------------------------------------------- controls */

function setMode(mode) {
  settings.mode = mode;
  saveSettings();
  state.recognizer?.setMode(mode);
  dom.modePill.textContent = MODE_PILLS[mode];
  dom.modeHint.textContent = MODE_HINTS[mode];
  document.querySelectorAll(".seg").forEach((btn) => {
    const on = btn.dataset.mode === mode;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-checked", String(on));
  });
}

function populateVoices(voices) {
  if (!voices.length) {
    dom.voiceHint.hidden = false;
    dom.voiceFields.hidden = true;
    return;
  }
  dom.voiceHint.hidden = true;
  dom.voiceSelect.replaceChildren();
  for (const voice of voices) {
    const option = document.createElement("option");
    option.value = voice.voiceURI;
    option.textContent = `${voice.name} (${voice.lang})`;
    dom.voiceSelect.append(option);
  }
  if (settings.voiceURI && voices.some((v) => v.voiceURI === settings.voiceURI)) {
    dom.voiceSelect.value = settings.voiceURI;
    state.speaker.voiceURI = settings.voiceURI;
  }
}

function applySettingsToUI() {
  applyTheme(settings.theme || "dark");
  setMode(settings.mode);

  dom.holdRange.value = settings.holdMs;
  dom.holdOut.textContent = `${(settings.holdMs / 1000).toFixed(2)}s`;
  dom.pauseRange.value = settings.pauseMs;
  dom.pauseOut.textContent = `${(settings.pauseMs / 1000).toFixed(2)}s`;

  dom.skeletonToggle.checked = settings.skeleton;
  dom.mirrorToggle.checked = settings.mirror;
  dom.viewport.classList.toggle("mirrored", settings.mirror);

  dom.modelToggle.checked = settings.useModel;
  if (dom.commandsToggle) dom.commandsToggle.checked = settings.commands !== false;
  dom.speakToggle.checked = settings.speak;
  if (dom.sfxToggle) {
    dom.sfxToggle.checked = settings.sfx !== false;
    sfx.enabled = settings.sfx !== false;
  }
  dom.voiceFields.hidden = !settings.speak;
  dom.rateRange.value = settings.rate;
  dom.rateOut.textContent = `${Number(settings.rate).toFixed(1)}×`;
  if (dom.pitchRange) {
    dom.pitchRange.value = settings.pitch || 1;
    dom.pitchOut.textContent = `${Number(settings.pitch || 1).toFixed(1)}`;
  }

  state.speaker.enabled = settings.speak;
  state.speaker.rate = settings.rate;
  state.speaker.pitch = settings.pitch || 1;
  state.speaker.voiceURI = settings.voiceURI;
  state.speaker.onVoicesChanged = populateVoices;
  populateVoices(state.speaker.voices);
  if (!Speaker.supported) {
    dom.speakToggle.disabled = true;
    dom.voiceHint.hidden = false;
    dom.voiceHint.textContent = "This browser does not support speech synthesis.";
  }
}

function transcriptText() {
  return state.words?.displayTranscript?.trim() || "";
}

async function copyTranscript() {
  const text = transcriptText();
  if (!text) return toast("Nothing to copy yet");
  try {
    await navigator.clipboard.writeText(text);
    toast("Transcript copied");
  } catch {
    toast("Clipboard blocked by the browser");
  }
}

function formatTimestampVTT(ms) {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const millis = Math.floor(ms % 1000);
  const pad = (n, z = 2) => String(n).padStart(z, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}.${pad(millis, 3)}`;
}

function formatTimestampSRT(ms) {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const millis = Math.floor(ms % 1000);
  const pad = (n, z = 2) => String(n).padStart(z, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)},${pad(millis, 3)}`;
}

function buildVTT(text, entries, startTime) {
  const lines = ["WEBVTT - Signal Gesture Transcript", ""];
  const t0 = startTime || (entries.length ? entries[0].timestampMs : Date.now());
  entries.forEach((entry, i) => {
    const startMs = Math.max(0, (entry.timestampMs || Date.now()) - t0);
    const endMs = startMs + 2000;
    lines.push(String(i + 1));
    lines.push(`${formatTimestampVTT(startMs)} --> ${formatTimestampVTT(endMs)}`);
    lines.push(entry.word);
    lines.push("");
  });
  return lines.join("\n");
}

function buildSRT(text, entries, startTime) {
  const lines = [];
  const t0 = startTime || (entries.length ? entries[0].timestampMs : Date.now());
  entries.forEach((entry, i) => {
    const startMs = Math.max(0, (entry.timestampMs || Date.now()) - t0);
    const endMs = startMs + 2000;
    lines.push(String(i + 1));
    lines.push(`${formatTimestampSRT(startMs)} --> ${formatTimestampSRT(endMs)}`);
    lines.push(entry.word);
    lines.push("");
  });
  return lines.join("\n");
}

function downloadTranscript() {
  const text = transcriptText();
  if (!text) return toast("Nothing to download yet");

  const format = dom.exportFormat?.value || "txt";
  let content = "";
  let mime = "text/plain;charset=utf-8";
  const filename = `signal-transcript-${Date.now()}.${format}`;

  if (format === "vtt") {
    mime = "text/vtt;charset=utf-8";
    content = buildVTT(text, state.entries, state.sessionStartTime);
  } else if (format === "srt") {
    mime = "application/x-subrip;charset=utf-8";
    content = buildSRT(text, state.entries, state.sessionStartTime);
  } else if (format === "json") {
    mime = "application/json;charset=utf-8";
    content = JSON.stringify(
      {
        application: "Signal",
        exportedAt: new Date().toISOString(),
        transcript: text,
        totalWords: state.entries.length,
        entries: state.entries,
      },
      null,
      2,
    );
  } else {
    const lines = [
      `Signal transcript — ${new Date().toLocaleString()}`,
      "",
      text,
      "",
      "Word log",
      ...state.entries.map((e) => `  ${e.time}  ${e.word}`),
    ];
    content = lines.join("\n");
  }

  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
  toast(`Exported as .${format.toUpperCase()}`);
}

function openPresenter() {
  if (state.presenter && !state.presenter.closed) {
    state.presenter.focus();
    return;
  }
  state.presenter = window.open("./presenter.html", "signal-captions", "width=980,height=260");
  if (!state.presenter) return toast("Popup blocked — allow popups for this site");
  toast("Share that window in your call");
  // The new window subscribes on load, so resend once it is listening.
  setTimeout(render, 700);
}

function wire() {
  dom.startBtn.addEventListener("click", startCamera);

  dom.themeToggleBtn?.addEventListener("click", () => {
    const next = settings.theme === "light" ? "dark" : "light";
    applyTheme(next);
    saveSettings();
  });

  const dockTabs = [...document.querySelectorAll(".dock-tab")];
  dockTabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") return;
      e.preventDefault();
      let nextIdx = idx;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % dockTabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + dockTabs.length) % dockTabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = dockTabs.length - 1;
      const targetTab = dockTabs[nextIdx];
      activateTab(targetTab.dataset.tab);
      targetTab.focus();
    });
  });

  document.querySelectorAll(".seg").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  dom.holdRange.addEventListener("input", (e) => {
    settings.holdMs = Number(e.target.value);
    dom.holdOut.textContent = `${(settings.holdMs / 1000).toFixed(2)}s`;
    saveSettings();
  });
  dom.pauseRange.addEventListener("input", (e) => {
    settings.pauseMs = Number(e.target.value);
    if (state.words) state.words.pauseMs = settings.pauseMs;
    dom.pauseOut.textContent = `${(settings.pauseMs / 1000).toFixed(2)}s`;
    saveSettings();
  });

  dom.speakToggle.addEventListener("change", (e) => {
    settings.speak = e.target.checked;
    state.speaker.enabled = settings.speak;
    dom.voiceFields.hidden = !settings.speak || !state.speaker.voices.length;
    if (!settings.speak) state.speaker.stop();
    saveSettings();
  });
  dom.sfxToggle?.addEventListener("change", (e) => {
    settings.sfx = e.target.checked;
    sfx.enabled = settings.sfx;
    saveSettings();
  });
  document.querySelectorAll(".punct-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.punct;
      if (p) {
        state.words?.addPunctuation(p);
        state.lastCommitted = "";
        render();
        sfx.playLock();
      }
    });
  });
  dom.voiceSelect.addEventListener("change", (e) => {
    settings.voiceURI = e.target.value;
    state.speaker.voiceURI = settings.voiceURI;
    saveSettings();
  });
  dom.rateRange.addEventListener("input", (e) => {
    settings.rate = Number(e.target.value);
    state.speaker.rate = settings.rate;
    dom.rateOut.textContent = `${settings.rate.toFixed(1)}×`;
    saveSettings();
  });
  dom.pitchRange?.addEventListener("input", (e) => {
    settings.pitch = Number(e.target.value);
    state.speaker.pitch = settings.pitch;
    dom.pitchOut.textContent = `${settings.pitch.toFixed(1)}`;
    saveSettings();
  });
  dom.voiceTestBtn?.addEventListener("click", () => {
    state.speaker.testVoice();
  });
  dom.speakAllBtn.addEventListener("click", () => {
    const text = transcriptText();
    if (!text) return toast("Nothing to read yet");
    state.speaker.say(text);
  });

  dom.spaceBtn.addEventListener("click", () => {
    state.words?.addSpace();
    state.lastCommitted = "";
    render();
  });
  dom.backBtn.addEventListener("click", () => {
    state.words?.backspace();
    render();
  });
  dom.undoBtn.addEventListener("click", () => {
    if (state.words?.undo()) {
      state.lastCommitted = "";
      render();
    }
  });
  dom.clearBtn.addEventListener("click", () => {
    clearSessionTranscript();
    toast("Transcript cleared");
  });
  dom.copyBtn.addEventListener("click", copyTranscript);
  dom.downloadBtn.addEventListener("click", downloadTranscript);
  dom.presentBtn.addEventListener("click", openPresenter);

  dom.skeletonToggle.addEventListener("change", (e) => {
    settings.skeleton = e.target.checked;
    saveSettings();
  });
  dom.mirrorToggle.addEventListener("change", (e) => {
    settings.mirror = e.target.checked;
    dom.viewport.classList.toggle("mirrored", settings.mirror);
    saveSettings();
  });
  dom.cameraSelect.addEventListener("change", (e) => {
    settings.cameraId = e.target.value;
    saveSettings();
    startCamera();
  });
  dom.cameraToggleBtn?.addEventListener("click", () => {
    if (state.running) {
      stopCamera();
      toast("Camera paused");
    } else {
      startCamera();
    }
  });

  dom.modelToggle.addEventListener("change", (e) => {
    settings.useModel = e.target.checked;
    if (state.recognizer) {
      state.recognizer.useModel = settings.useModel;
      state.recognizer.reset();
    }
    saveSettings();
    toast(settings.useModel ? "Using trained model for letters" : "Using shape rules only");
  });
  dom.commandsToggle?.addEventListener("change", (e) => {
    settings.commands = e.target.checked;
    saveSettings();
    toast(settings.commands ? "Hands-free studio commands enabled" : "Studio commands paused");
  });

  dom.calibExport.addEventListener("click", () => {
    const text = state.calibration.toJSONL();
    if (!text) return toast("No samples recorded yet");
    const blob = new Blob([text], { type: "application/jsonl" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "gesture_landmarks.jsonl";
    link.click();
    URL.revokeObjectURL(url);
    toast(`Exported ${state.calibration.total} samples`);
  });

  dom.calibImport.addEventListener("click", () => dom.calibFile.click());
  dom.calibFile.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const added = state.calibration.fromJSONL(await file.text());
      state.recognizer?.reset();
      syncVocabularyUI();
      toast(added ? `Imported ${added} samples` : "No usable samples in that file");
    } catch (error) {
      toast(`Could not read that file: ${error.message}`);
    }
    event.target.value = "";
  });

  dom.calibSelect.addEventListener("change", refreshCalibrationUI);
  dom.calibRecord.addEventListener("click", startRecording);
  dom.calibForget.addEventListener("click", () => {
    const label = dom.calibSelect.value;
    state.calibration.clear(label);
    state.recognizer?.reset();
    refreshCalibrationUI();
    toast(`Forgot your samples for ${labelToText(label)}`);
  });
  dom.calibDeleteCustom?.addEventListener("click", () => {
    const label = dom.calibSelect.value;
    const text = labelToText(label);
    if (state.calibration.deleteCustomPhrase(label)) {
      state.recognizer?.reset();
      syncVocabularyUI();
      toast(`Removed custom shortcut “${text}”`);
    }
  });
  dom.customPhraseAdd?.addEventListener("click", () => {
    addCustomShortcut(dom.customPhraseInput?.value || "");
  });
  dom.customPhraseInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      addCustomShortcut(dom.customPhraseInput.value);
    }
  });
  dom.shortcutPresets?.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => addCustomShortcut(chip.dataset.phrase));
  });

  dom.coachDeck?.addEventListener("change", (e) => {
    state.practice.setDeck(e.target.value, performance.now());
    state.lastCommitted = "";
    refreshCoachUI();
  });
  dom.coachToggle?.addEventListener("click", () => {
    state.practicing = !state.practicing;
    clearTimeout(state.coachTimer);
    if (state.practicing && !state.running) startCamera();
    state.practice.promptStartedAt = performance.now();
    state.lastCommitted = "";
    state.recognizer?.reset();
    refreshCoachUI();
    toast(state.practicing ? "Practice Coach started — captions paused" : "Practice Coach stopped");
  });
  dom.coachSkip?.addEventListener("click", () => {
    clearTimeout(state.coachTimer);
    state.practice.skip(performance.now());
    state.lastCommitted = "";
    refreshCoachUI();
  });
  dom.coachTeachBtn?.addEventListener("click", () => {
    const target = state.practice.currentTarget;
    state.practicing = false;
    clearTimeout(state.coachTimer);
    refreshCoachUI();
    activateTab("teach");
    dom.calibSelect.value = target;
    refreshCalibrationUI();
    dom.calibRecord.focus();
    toast(`Selected ${labelToText(target)} — click Record to tune your hand`);
  });

  dom.guideBtn.addEventListener("click", () => dom.guideDialog.showModal());
  dom.guideClose.addEventListener("click", () => dom.guideDialog.close());
  dom.guideSearch.addEventListener("input", (e) => renderGuide(e.target.value));

  let dialogPointerDownOutside = false;
  dom.guideDialog.addEventListener("pointerdown", (e) => {
    dialogPointerDownOutside = e.target === dom.guideDialog;
  });
  dom.guideDialog.addEventListener("pointerup", (e) => {
    if (dialogPointerDownOutside && e.target === dom.guideDialog && dom.guideDialog.open) {
      dom.guideDialog.close();
    }
    dialogPointerDownOutside = false;
  });

  document.addEventListener("keydown", onKeyDown);
  window.addEventListener("beforeunload", () => {
    state.stream?.getTracks().forEach((t) => t.stop());
    state.speaker.stop();
  });
}

function emptyHistoryRow() {
  const li = document.createElement("li");
  li.className = "history-empty";
  li.textContent = "Committed words will be listed here with timestamps.";
  return li;
}

function onKeyDown(event) {
  if (dom.guideDialog.open) return;
  // event.target is not always an Element (it can be the document), and
  // Document has no matches() — guard before asking.
  const target = event.target;
  if (target instanceof Element && target.matches("input, textarea, select")) return;
  if (!state.words) return;

  const key = event.key.toLowerCase();

  if ((event.metaKey || event.ctrlKey) && key === "z") {
    event.preventDefault();
    if (state.words.undo()) {
      state.lastCommitted = "";
      render();
    }
    return;
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;

  if (event.key === " ") {
    event.preventDefault();
    state.words.addSpace();
    state.lastCommitted = "";
  } else if (event.key === "." || event.key === "," || event.key === "?" || event.key === "!") {
    event.preventDefault();
    state.words.addPunctuation(event.key);
    state.lastCommitted = "";
    sfx.playLock();
    render();
    return;
  } else if (event.key === "Backspace") {
    event.preventDefault();
    state.words.backspace();
  } else if (event.key >= "1" && event.key <= "4" && state.words.suggestions.length >= Number(event.key)) {
    event.preventDefault();
    acceptSuggestion(state.words.suggestions[Number(event.key) - 1]);
    return;
  } else if (key === "c") {
    clearSessionTranscript();
    return;
  } else if (key === "v") {
    return void copyTranscript();
  } else if (key === "e") {
    return void downloadTranscript();
  } else if (key === "p") {
    return void openPresenter();
  } else if (key === "f") {
    dom.mirrorToggle.checked = !dom.mirrorToggle.checked;
    settings.mirror = dom.mirrorToggle.checked;
    dom.viewport.classList.toggle("mirrored", settings.mirror);
    saveSettings();
    toast(settings.mirror ? "Video mirrored" : "Video unmirrored");
    return;
  } else if (key === "s") {
    return void state.speaker.say(transcriptText());
  } else if (key === "h") {
    dom.skeletonToggle.checked = !dom.skeletonToggle.checked;
    settings.skeleton = dom.skeletonToggle.checked;
    saveSettings();
    return;
  } else if (key === "m") {
    const next = MODE_ORDER[(MODE_ORDER.indexOf(settings.mode) + 1) % MODE_ORDER.length];
    setMode(next);
    toast(MODE_PILLS[next]);
    return;
  } else if (event.key === "?") {
    dom.guideDialog.showModal();
    return;
  } else {
    return;
  }
  render();
}

/* ----------------------------------------------------------------- init */

function init() {
  if (!navigator.mediaDevices?.getUserMedia) {
    dom.startBtn.disabled = true;
    dom.onboardNote.textContent =
      "This browser has no camera API. Try Chrome, Edge, or Safari over HTTPS.";
    setStatus(dom.statusCamera, "unsupported", "bad");
    return;
  }

  // Register offline Service Worker for PWA
  if ("serviceWorker" in navigator && location.protocol !== "file:") {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    });
  }

  state.channel = new BroadcastChannel(CHANNEL);
  applySettingsToUI();
  syncVocabularyUI();
  refreshCoachUI();
  wire();

  loadAssets().catch((error) => {
    setStatus(dom.statusModel, "failed", "bad");
    dom.onboardNote.textContent = `Could not load the recognizer: ${error.message}`;
  });
}

init();

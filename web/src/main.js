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
  MODE_NUMBERS,
} from "./classifier.js?v=38";
import { SpellCorrector, WordProcessor } from "./words.js?v=38";
import { COOLDOWN_MS, holdNeutral, holdUpdate, markCommitted } from "./commit.js?v=38";
import { DEMO_FPS, demoFrames } from "./demo.js?v=38";
import { DEMO_POSES, DEMO_SIZE, DEMO_TEXT } from "./demo-data.js?v=38";
import { Speaker } from "./speech.js?v=38";
import { groupLabels, shapeFor, VOCABULARY } from "./guide.js?v=38";
import { Calibration, SequenceRecorder, MIN_SAMPLES } from "./calibration.js?v=38";
import { Recognizer } from "./recognizer.js?v=38";
import { fromTasksHandedness } from "./features.js?v=38";
import { SequenceClassifier } from "./sequence.js?v=38";
import { sfx } from "./audio.js?v=38";
import {
  INDEX_TIP,
  PINKY_TIP,
  WRIST,
  fingerStates,
  palmSize,
} from "./geometry.js?v=38";
import {
  CMD_BACK,
  CMD_CLEAR,
  CMD_SPACE,
  CMD_SPEAK,
  detectStudioCommand,
} from "./commands.js?v=38";
import { coachFeedback, PracticeSession } from "./practice.js?v=38";
import { renderHand, hasDiagram } from "./handshape.js?v=38";
import { GestureGuideController } from "./ui-guide.js?v=38";
import { FloatingCaptionWindow, CaptionedClipRecorder } from "./pip.js?v=38";
import { SessionStore, SpeechListener, buildTranscriptDownload } from "./session.js?v=38";
import { translatePhrase, translateText } from "./translate.js?v=38";
import {
  FrameBudgetMonitor,
  PERF_AUTO,
  formatTelemetryPill,
  formatTelemetryStatus,
} from "./telemetry.js?v=38";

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

/** Content hash of the exported models, stamped by tools/export_web_assets.py. */
const MODEL_VERSION = "5a78d03ad7";
const CHANNEL = "signal-captions";
const HOLD_CIRCUMFERENCE = 128.8;
const STORAGE_KEY = "signal.settings.v1";

const MODE_HINTS = {
  [MODE_ALL]: "Everything at once. Switch to Letters when fingerspelling a name.",
  [MODE_WORDS]: "Only whole words and phrases — fastest for conversation.",
  [MODE_LETTERS]: "A–Z fingerspelling. Digits shaped like letters (0, 2, 4, 9) read as O, V, B, F here.",
  [MODE_NUMBERS]: "Only 0–9, so 0, 2, 4 and 9 are not read as O, V, B and F.",
};
const MODE_PILLS = {
  [MODE_ALL]: "All gestures",
  [MODE_WORDS]: "Words only",
  [MODE_LETTERS]: "Letters only",
  [MODE_NUMBERS]: "Numbers only",
};
const MODE_ORDER = [MODE_ALL, MODE_WORDS, MODE_LETTERS, MODE_NUMBERS];

const el = (id) => document.getElementById(id);
const dom = Object.fromEntries(
  [
    "viewport", "video", "overlay", "onboard", "onboard-note", "start-btn", "demo-btn",
    "hud", "fps-pill", "mode-pill", "readout", "readout-label", "readout-pct",
    "readout-meter", "readout-meta", "readout-source", "readout-alt",
    "hold", "hold-fill", "hold-text",
    "caption", "suggestions", "caption-sub", "correction", "mic-btn", "speak-all-btn", "pip-btn",
    "history", "download-btn", "export-format", "session-stats",
    "mode-hint", "model-toggle", "model-accuracy", "hold-range", "hold-out", "pause-range", "pause-out",
    "lang-select", "speak-toggle", "voice-fields", "voice-select", "rate-range", "rate-out",
    "voice-test-btn", "pitch-range", "pitch-out",
    "voice-hint",
    "space-btn", "undo-btn", "back-btn", "copy-btn", "clip-btn", "clear-btn", "present-btn",
    "camera-field", "camera-select", "camera-toggle-btn", "perf-select", "skeleton-toggle", "mirror-toggle",
    "status-model", "status-labels", "status-camera", "status-latency",
    "guide-btn", "guide-dialog", "guide-close", "guide-search", "guide-groups",
    "calib-select", "calib-record", "calib-record-motion", "calib-forget", "calib-delete-custom",
    "calib-status", "calib-meter", "calib-progress", "calib-hint", "calib-summary",
    "calib-export", "seq-export", "calib-import", "calib-file",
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
  lang: "en",
  speak: false,
  sfx: true,
  commands: true,
  voiceURI: null,
  rate: 1,
  pitch: 1,
  skeleton: true,
  mirror: true,
  perfMode: PERF_AUTO,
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
  pip: new FloatingCaptionWindow(),
  clipRecorder: new CaptionedClipRecorder(),
  sessionStore: new SessionStore(),
  speechListener: null,
  guide: null,
  stream: null,
  running: false,
  /** Camera-free demo playback: { frames, shown, start } while it plays. */
  demo: null,
  currentLabel: null,
  holdStart: 0,
  cooldownUntil: 0,
  lastCommitted: "",
  lastVideoTime: -1,
  telemetry: new FrameBudgetMonitor(),
  telemetryTicks: 0,
  channel: null,
  presenter: null,
  entries: [],
  sessionStartTime: null,
  calibration: new Calibration(),
  sequences: new SequenceRecorder(),
  practice: new PracticeSession(),
  practicing: false,
  coachLockUntil: 0,
  coachTimer: null,
  recording: null,
  motionRecording: null,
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
  state.channel?.postMessage({ type: "theme", theme: next });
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

/** Load once; the boot preload, camera and demo all share the same promise. */
let assetsPromise = null;
function ensureAssets() {
  assetsPromise ??= loadAssets().catch((error) => {
    assetsPromise = null; // let a later click retry
    throw error;
  });
  return assetsPromise;
}

async function loadAssets() {
  setStatus(dom.statusModel, "loading…");
  const runtime = await resolveRuntime();
  const { FilesetResolver, HandLandmarker } = runtime.module;

  const [vision, classifier, corrector, sequence] = await Promise.all([
    FilesetResolver.forVisionTasks(runtime.wasmBase),
    GestureClassifier.load(`./public/model/gesture_mlp.json?v=${MODEL_VERSION}`),
    SpellCorrector.load(`./public/model/words.json?v=${MODEL_VERSION}`),
    SequenceClassifier.load(`./public/model/sequence_mlp.json?v=${MODEL_VERSION}`).catch(
      () => new SequenceClassifier(),
    ),
  ]);
  state.runtimeSource = runtime.source;

  const landmarkerOptions = (delegate) => ({
    baseOptions: { modelAssetPath: runtime.task, delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.7,
    minTrackingConfidence: 0.6,
  });
  // No WebGL (hardware acceleration off, VMs, some Linux drivers) makes the
  // GPU delegate throw; the CPU delegate is slower but keeps the app working.
  try {
    state.landmarker = await HandLandmarker.createFromOptions(vision, landmarkerOptions("GPU"));
    state.delegate = "gpu";
  } catch {
    state.landmarker = await HandLandmarker.createFromOptions(vision, landmarkerOptions("CPU"));
    state.delegate = "cpu";
  }

  sequence.customRecorder = state.sequences;
  state.classifier = classifier;
  // Quote the model's own cross-validated score, so the page cannot go stale.
  const cv = classifier.metadata.cv_accuracy_mean;
  if (cv) dom.modelAccuracy.textContent = `${Math.round(cv * 100)}%`;
  state.recognizer = new Recognizer({
    classifier,
    calibration: state.calibration,
    motion: sequence,
  });
  state.recognizer.useModel = settings.useModel;
  state.recognizer.setMode(settings.mode);
  state.words = new WordProcessor(corrector, { pauseMs: settings.pauseMs });
  restoreSavedSession();

  setStatus(
    dom.statusModel,
    `ready (${runtime.source === "vendored" ? "vendored" : "cdn"}${state.delegate === "cpu" ? ", cpu" : ""})`,
    "ok",
  );
  window.signalRestoreNote?.();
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
  state.guide?.build(vocab);
  buildCalibrationPicker(vocab, selectedLabel);
}

function restoreSavedSession() {
  const saved = state.sessionStore.load();
  if (!saved || !state.words) return;
  state.words.transcript = saved.transcript || "";
  state.entries = saved.entries || [];
  state.sessionStartTime = saved.sessionStartTime || null;
  if (state.entries.length) {
    dom.history.replaceChildren();
    for (const entry of state.entries) {
      appendHistoryDOM(entry);
    }
    updateSessionStats();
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
  if (state.demo) stopDemo();
  dom.startBtn.disabled = true;
  dom.startBtn.textContent = "Starting…";

  try {
    await ensureAssets();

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
  state.telemetry.reset();
  if (dom.statusLatency) setStatus(dom.statusLatency, "idle");
  if (dom.cameraToggleBtn) dom.cameraToggleBtn.textContent = "Resume camera";
  state.recognizer?.reset();
  refreshCalibrationUI();
}

/* ----------------------------------------------------------------- demo */

/**
 * Plays recorded hand poses through step(), the same path camera frames take,
 * so the recognizer, hold timer, autocorrect, captions and speech run for
 * real. Letters mode for its duration, whatever the visitor picked.
 */
async function startDemo() {
  if (state.running || state.demo) return;
  dom.demoBtn.disabled = true;
  dom.demoBtn.textContent = "Loading model…";
  let error = null;
  await ensureAssets().catch((e) => { error = e; });
  dom.demoBtn.disabled = false;
  dom.demoBtn.textContent = "Watch a demo";
  if (error) dom.onboardNote.textContent = `Could not load the model: ${error.message}`;
  if (error || state.running || state.demo) return; // the camera started while it loaded
  state.recognizer.setMode("letters");
  state.recognizer.reset();
  dom.overlay.width = DEMO_SIZE.width;
  dom.overlay.height = DEMO_SIZE.height;
  dom.viewport.classList.add("live", "demo");
  dom.viewport.classList.remove("mirrored"); // the poses are already drawn as a right hand seen in a mirror
  dom.hud.hidden = false;
  dom.readout.hidden = false;
  dom.modePill.textContent = `Demo · spelling “${DEMO_TEXT}”`;
  dom.fpsPill.textContent = `${DEMO_FPS} fps replay`;
  setStatus(dom.statusCamera, "demo");
  state.demo = { frames: demoFrames(DEMO_TEXT, DEMO_POSES), shown: -1, start: performance.now() };
  requestAnimationFrame(demoLoop);
}

function demoLoop() {
  const demo = state.demo;
  if (!demo) return;
  const now = performance.now();
  const due = Math.floor(((now - demo.start) * DEMO_FPS) / 1000);
  if (due >= demo.frames.length) {
    stopDemo();
    toast("That was the real recognizer. Enable the camera to sign yourself.");
    return;
  }
  if (due > demo.shown) {
    demo.shown = due;
    const hand = demo.frames[due];
    const ctx = dom.overlay.getContext("2d");
    ctx.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
    if (hand) drawSkeleton(ctx, hand, dom.overlay.width, dom.overlay.height);
    step(hand, "Right", now);
  }
  requestAnimationFrame(demoLoop);
}

function stopDemo() {
  state.demo = null;
  dom.overlay.getContext("2d")?.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
  dom.viewport.classList.remove("live", "demo");
  dom.viewport.classList.toggle("mirrored", settings.mirror);
  dom.hud.hidden = true;
  dom.readout.hidden = true;
  dom.hold.hidden = true;
  dom.demoBtn.disabled = false;
  dom.demoBtn.textContent = "Watch again";
  dom.modePill.textContent = MODE_PILLS[settings.mode];
  setStatus(dom.statusCamera, "off");
  state.recognizer?.setMode(settings.mode);
  state.recognizer?.reset();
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
    handedness: fromTasksHandedness(result.handednesses?.[bestIdx]?.[0]?.categoryName, "Right"),
    secondaryHandedness:
      secondIdx >= 0
        ? fromTasksHandedness(result.handednesses?.[secondIdx]?.[0]?.categoryName, "Left")
        : "Left",
    count: hands.length,
  };
}

function updateLatencyStatus(snap) {
  if (!dom.statusLatency) return;
  const formatted = formatTelemetryStatus(snap);
  setStatus(dom.statusLatency, formatted.text, formatted.kind);
}

function loop() {
  if (!state.running) return;
  const now = performance.now();
  const { video, overlay } = dom;

  if (
    video.readyState >= 2 &&
    video.currentTime !== state.lastVideoTime &&
    state.telemetry.shouldProcess(now)
  ) {
    state.lastVideoTime = video.currentTime;
    const inferStart = performance.now();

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

    const snap = state.telemetry.record(now, performance.now() - inferStart);
    dom.fpsPill.textContent = formatTelemetryPill(snap);
    state.telemetryTicks = (state.telemetryTicks + 1) % 8;
    if (state.telemetryTicks === 1) {
      updateLatencyStatus(snap);
    }
  }

  requestAnimationFrame(loop);
}

function clearSessionTranscript() {
  state.words?.clear();
  state.lastCommitted = "";
  state.entries = [];
  state.sessionStartTime = null;
  state.sessionStore.clear();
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

  if (landmarks && state.motionRecording) {
    captureMotionFrame(landmarks, handedness, secondaryLandmarks, now);
  }

  // Recording should not also be typing.
  if (state.recording || state.motionRecording) {
    const activeRec = state.recording || state.motionRecording;
    dom.readoutLabel.textContent = state.motionRecording
      ? `Motion: ${labelToText(activeRec.label)}`
      : `Recording ${labelToText(activeRec.label)}`;
    if (state.recording) {
      dom.readoutPct.textContent = `${state.recording.taken} / ${RECORD_TARGET}`;
      dom.readoutMeter.style.width = `${(state.recording.taken / RECORD_TARGET) * 100}%`;
    } else {
      const pct = Math.min(100, Math.round(((now - activeRec.startedAt) / 900) * 100));
      dom.readoutPct.textContent = `${pct}%`;
      dom.readoutMeter.style.width = `${pct}%`;
    }
    if (dom.readoutMeta) dom.readoutMeta.hidden = true;
    dom.hold.hidden = true;
    return;
  }

  if (state.practicing && now >= state.coachLockUntil) {
    updateLiveCoachCue(landmarks, handedness);
  }

  const text = labelToText(label);

  if (!label) {
    // After a short neutral pause the same letter may be signed again ("LL").
    holdNeutral(state, now);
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

  const SOURCE_NAMES = {
    you: state.calibration.mode === "softmax-nn" ? "Personal NN" : "Your calibration",
    model: "Neural MLP",
    "sequence-nn": twoHands ? "2-Hand Sequence NN" : "Sequence NN",
    "sequence-custom": twoHands ? "Your 2-Hand Motion" : "Your Motion",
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

  const instant = source === "motion" || source === "sequence-nn" || source === "sequence-custom";
  const { progress, commit } = holdUpdate(state, label, now, settings.holdMs, { instant });
  if (instant) {
    if (commit) commitRecognizedGesture(label, text, category, now);
    render(now);
    return;
  }

  dom.hold.hidden = false;
  dom.holdText.textContent = text;
  dom.holdFill.style.strokeDashoffset = String(HOLD_CIRCUMFERENCE * (1 - progress));
  if (commit) commitRecognizedGesture(label, text, category, now);

  render();
}

function commitRecognizedGesture(label, text, category, now) {
  state.cooldownUntil = now + COOLDOWN_MS;
  state.words?.clearPreview();
  dom.hold.hidden = true;

  if (state.practicing) {
    if (label === state.practice.currentTarget) {
      const hit = state.practice.recordHit(now);
      state.lastCommitted = label;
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

  const finalText = category === "phrase" ? translatePhrase(text, settings.lang) : text;
  state.words.addGesture(finalText, category);
  markCommitted(state, label, now);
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

function appendHistoryDOM(entry) {
  const li = document.createElement("li");
  const w = document.createElement("span");
  w.className = "history-word";
  if (entry.speaker === "Caller") {
    const badge = document.createElement("span");
    badge.className = "history-speaker";
    badge.textContent = "Caller";
    w.append(badge, document.createTextNode(entry.word));
  } else {
    w.textContent = entry.word;
  }
  const t = document.createElement("span");
  t.className = "history-time";
  t.textContent = entry.time;
  li.append(w, t);
  dom.history.append(li);
}

function addHistory(word, speaker = "You") {
  const time = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const timestampMs = Date.now();
  const entry = { word, time, timestampMs, speaker };
  state.entries.push(entry);

  if (state.entries.length === 1) {
    dom.history.replaceChildren();
    state.sessionStartTime = timestampMs;
  }
  appendHistoryDOM(entry);
  dom.history.scrollTop = dom.history.scrollHeight;
  updateSessionStats();
  saveSessionSnapshot();
}

function saveSessionSnapshot() {
  state.sessionStore.save({
    transcript: state.words?.transcript || "",
    entries: state.entries,
    sessionStartTime: state.sessionStartTime,
  });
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
  const { calibration, sequences } = state;
  const label = dom.calibSelect.value;
  const isCustom = calibration.isCustom(label);
  const count = label ? calibration.countFor(label) : 0;
  const seqCount = label ? sequences.countFor(label) : 0;
  const trained = calibration.trainedLabels.length;
  const nnAcc = calibration.neuralAccuracy;

  dom.calibSummary.textContent = trained
    ? (nnAcc !== null
        ? `${trained} gestures · NN ${Math.round(nnAcc * 100)}%`
        : `${trained} gesture${trained === 1 ? "" : "s"} tuned`)
    : (sequences.total ? `${sequences.total} motion clip${sequences.total === 1 ? "" : "s"}` : "not calibrated");

  const busy = Boolean(state.recording || state.motionRecording);
  dom.calibForget.disabled = (count === 0 && seqCount === 0) || busy;
  dom.calibExport.disabled = calibration.total === 0;
  if (dom.seqExport) dom.seqExport.disabled = sequences.total === 0;
  dom.calibRecord.disabled = !state.running || busy;
  if (dom.calibRecordMotion) dom.calibRecordMotion.disabled = !state.running || busy;
  if (dom.calibDeleteCustom) {
    dom.calibDeleteCustom.hidden = !isCustom || busy;
  }

  for (const option of dom.calibSelect.options) {
    const n = calibration.countFor(option.value);
    const sn = sequences.countFor(option.value);
    const base = labelToText(option.value);
    const parts = [];
    if (n) parts.push(`${n} pose${n === 1 ? "" : "s"}`);
    if (sn) parts.push(`${sn} motion${sn === 1 ? "" : "s"}`);
    option.textContent = parts.length ? `${base} — ${parts.join(", ")}` : base;
  }
  dom.calibSelect.value = label;

  if (busy) return;

  if (!state.running) {
    dom.calibHint.textContent = isCustom
      ? "Custom shortcut ready — enable camera to record its pose or motion."
      : "Enable the camera to record pose samples or custom motion clips.";
  } else if (!count && !seqCount) {
    dom.calibHint.textContent = isCustom
      ? `Hold a hand shape for “${labelToText(label)}” (${RECORD_TARGET} poses) or record a 0.9s motion.`
      : `No samples yet. Record ${RECORD_TARGET} steady poses or a 0.9s motion trajectory.`;
  } else if (seqCount > 0 && !count) {
    dom.calibHint.textContent = `${seqCount} motion clip${seqCount === 1 ? "" : "s"} active in Sequence matcher.`;
  } else if (count < MIN_SAMPLES) {
    dom.calibHint.textContent =
      `${count} recorded — ${MIN_SAMPLES - count} more before it is used.`;
  } else {
    dom.calibHint.textContent = `${count} samples — your version is matched first.`;
  }
}

function startRecording() {
  if (!state.running || state.recording || state.motionRecording) return;
  const label = dom.calibSelect.value;
  if (!label) return;

  state.recording = { label, taken: 0, lastAt: 0, failed: false };
  dom.calibStatus.hidden = false;
  dom.calibRecord.disabled = true;
  if (dom.calibRecordMotion) dom.calibRecordMotion.disabled = true;
  dom.calibForget.disabled = true;
  dom.calibHint.textContent =
    `Hold ${labelToText(label)} steady, moving your hand slightly between samples.`;
  updateRecordingMeter();
}

function startMotionRecording() {
  if (!state.running || state.recording || state.motionRecording) return;
  const label = dom.calibSelect.value;
  if (!label) return;

  state.motionRecording = { label, startedAt: performance.now(), frames: [] };
  dom.calibStatus.hidden = false;
  dom.calibRecord.disabled = true;
  if (dom.calibRecordMotion) dom.calibRecordMotion.disabled = true;
  dom.calibForget.disabled = true;
  dom.calibProgress.textContent = "0.9s";
  dom.calibMeter.style.width = "0%";
  dom.calibHint.textContent = `Perform the motion for ${labelToText(label)} smoothly now…`;
}

function captureMotionFrame(landmarks, handedness, secondaryLandmarks, now) {
  const rec = state.motionRecording;
  if (!rec) return;
  const w = dom.overlay.width;
  const h = dom.overlay.height;
  const pixels = landmarks.map((p) => ({ x: p.x * w, y: p.y * h }));
  const palm = palmSize(pixels);
  if (palm >= 8) {
    const states = fingerStates(pixels, handedness);
    const wrist = pixels[WRIST];
    const indexTip = pixels[INDEX_TIP];
    const pinkyTip = pixels[PINKY_TIP];
    const twoHands = Boolean(secondaryLandmarks && secondaryLandmarks.length >= 21);
    let dx2 = 0;
    let dy2 = 0;
    let tipDist = 0;
    if (twoHands) {
      const sPix = secondaryLandmarks.map((p) => ({ x: p.x * w, y: p.y * h }));
      dx2 = sPix[WRIST].x - wrist.x;
      dy2 = sPix[WRIST].y - wrist.y;
      tipDist = Math.hypot(sPix[INDEX_TIP].x - indexTip.x, sPix[INDEX_TIP].y - indexTip.y);
    }
    rec.frames.push({
      t: now,
      ix: indexTip.x,
      iy: indexTip.y,
      px: pinkyTip.x,
      py: pinkyTip.y,
      wx: wrist.x,
      wy: wrist.y,
      palm,
      states,
      twoHands,
      dx2,
      dy2,
      tipDist,
    });
  }

  const pct = Math.min(100, Math.round(((now - rec.startedAt) / 900) * 100));
  dom.calibMeter.style.width = `${pct}%`;
  dom.calibProgress.textContent = `${((now - rec.startedAt) / 1000).toFixed(1)}s`;

  if (now - rec.startedAt >= 900) {
    state.motionRecording = null;
    dom.calibStatus.hidden = true;
    const saved = state.sequences.addClip(rec.label, rec.frames);
    state.recognizer?.reset();
    refreshCalibrationUI();
    toast(
      saved
        ? `Saved custom motion clip for ${labelToText(rec.label)}`
        : "Not enough motion frames — keep your hand inside the frame",
    );
  }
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

  state.channel?.postMessage({
    type: "caption",
    text: committed,
    live: buffer,
    theme: settings.theme || "dark",
  });
  state.pip.update({ text: committed, live: buffer });
  saveSessionSnapshot();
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
  const perfMode = state.telemetry.setMode(settings.perfMode);
  settings.perfMode = perfMode;
  if (dom.perfSelect) dom.perfSelect.value = perfMode;
  updateLatencyStatus(state.telemetry.snapshot());

  dom.modelToggle.checked = settings.useModel;
  if (dom.commandsToggle) dom.commandsToggle.checked = settings.commands !== false;
  if (dom.langSelect) {
    dom.langSelect.value = settings.lang || "en";
    state.speaker.setLanguage(settings.lang || "en");
  }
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

function downloadTranscript() {
  const text = transcriptText();
  if (!text && !state.entries.length) return toast("Nothing to download yet");

  const format = dom.exportFormat?.value || "txt";
  const { mime, filename, content } = buildTranscriptDownload(
    format,
    text,
    state.entries,
    state.sessionStartTime,
  );
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
  toast(`Exported as .${format.toUpperCase()}`);
}

async function openFloatingPip() {
  const text = state.words?.transcript || "";
  const live = state.words?.buffer || "";
  if (FloatingCaptionWindow.supported) {
    try {
      await state.pip.open({ text, live });
      toast("Captions pinned always-on-top");
      return;
    } catch {
      /* Fall back cleanly to classic presenter window */
    }
  }
  toast("Floating PiP unsupported here — opening Presenter window");
  openPresenter();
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
  dom.demoBtn.addEventListener("click", startDemo);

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
  dom.langSelect?.addEventListener("change", (e) => {
    settings.lang = e.target.value || "en";
    saveSettings();
    state.speaker.setLanguage(settings.lang);
    state.speechListener?.setLanguage(settings.lang);
    populateVoices(state.speaker.voices);
    toast(`Language set to ${e.target.selectedOptions?.[0]?.textContent || settings.lang}`);
  });
  dom.speakAllBtn.addEventListener("click", async () => {
    const text = transcriptText();
    if (!text) return toast("Nothing to read yet");
    const spoken = settings.lang !== "en" ? await translateText(text, settings.lang) : text;
    state.speaker.say(spoken);
  });
  dom.pipBtn?.addEventListener("click", openFloatingPip);
  dom.micBtn?.addEventListener("click", () => {
    if (!SpeechListener.supported) {
      toast("Speech recognition is unavailable in this browser");
      return;
    }
    if (state.speechListener?.active) {
      state.speechListener.stop();
      toast("Caller microphone paused");
    } else {
      if (state.speechListener?.start()) toast("Listening to caller microphone…");
    }
  });
  dom.clipBtn?.addEventListener("click", async () => {
    if (!state.clipRecorder.recording) {
      if (!state.running) return toast("Enable camera first to record a captioned clip");
      const started = state.clipRecorder.start({
        video: dom.video,
        overlay: dom.overlay,
        getMirror: () => settings.mirror,
        getCaptionText: () => transcriptText(),
      });
      if (!started) return toast("Video clip recording is unsupported in this browser");
      dom.clipBtn.textContent = "Save Clip";
      dom.clipBtn.classList.add("is-recording");
      toast("Recording captioned video clip…");
    } else {
      dom.clipBtn.textContent = "Record Clip";
      dom.clipBtn.classList.remove("is-recording");
      const blob = await state.clipRecorder.stopAndBuildBlob();
      if (!blob || !blob.size) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `signal-clip-${Date.now()}.webm`;
      a.click();
      URL.revokeObjectURL(url);
      toast("Saved captioned .webm video clip");
    }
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
  dom.perfSelect?.addEventListener("change", (e) => {
    settings.perfMode = state.telemetry.setMode(e.target.value);
    updateLatencyStatus(state.telemetry.snapshot());
    saveSettings();
    const label =
      settings.perfMode === "eco"
        ? "Battery saver (15 fps)"
        : settings.perfMode === "full"
          ? "Full speed"
          : "Auto adaptive";
    toast(`Frame budget: ${label}`);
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

  dom.seqExport?.addEventListener("click", () => {
    const text = state.sequences.toJSONL();
    if (!text) return toast("No motion clips recorded yet");
    const blob = new Blob([text], { type: "application/jsonl" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "gesture_sequences.jsonl";
    link.click();
    URL.revokeObjectURL(url);
    toast(`Exported ${state.sequences.total} motion clips`);
  });

  dom.calibImport.addEventListener("click", () => dom.calibFile.click());
  dom.calibFile.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      const addedPoses = state.calibration.fromJSONL(content);
      const addedSeqs = state.sequences.fromJSONL(content);
      state.recognizer?.reset();
      syncVocabularyUI();
      if (addedPoses || addedSeqs) {
        const parts = [];
        if (addedPoses) parts.push(`${addedPoses} pose sample${addedPoses === 1 ? "" : "s"}`);
        if (addedSeqs) parts.push(`${addedSeqs} motion clip${addedSeqs === 1 ? "" : "s"}`);
        toast(`Imported ${parts.join(" and ")}`);
      } else {
        toast("No usable pose or motion samples in that file");
      }
    } catch (error) {
      toast(`Could not read that file: ${error.message}`);
    }
    event.target.value = "";
  });

  dom.calibSelect.addEventListener("change", refreshCalibrationUI);
  dom.calibRecord.addEventListener("click", startRecording);
  dom.calibRecordMotion?.addEventListener("click", startMotionRecording);
  dom.calibForget.addEventListener("click", () => {
    const label = dom.calibSelect.value;
    state.calibration.clear(label);
    state.sequences.clear(label);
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
  dom.guideSearch.addEventListener("input", (e) => state.guide?.render(e.target.value));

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
  // Read by boot-check.js: the module ran, so a slow load is not a failed one.
  window.signalBooted = true;
  if (!navigator.mediaDevices?.getUserMedia) {
    dom.startBtn.disabled = true;
    dom.onboardNote.textContent =
      "This browser has no camera API. Try Chrome, Edge, or Safari over HTTPS, or watch the demo.";
    setStatus(dom.statusCamera, "unsupported", "bad");
    dom.demoBtn.addEventListener("click", startDemo);
    return;
  }

  // Register offline Service Worker for PWA
  if ("serviceWorker" in navigator && location.protocol !== "file:") {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    });
  }

  state.channel = new BroadcastChannel(CHANNEL);
  state.channel.onmessage = (event) => {
    if (event.data?.type === "ready") render();
  };
  state.guide = new GestureGuideController({
    container: dom.guideGroups,
    searchInput: dom.guideSearch,
    isCustom: (label) => state.calibration.isCustom(label),
    onSelectTeach: (item) => {
      activateTab("teach");
      dom.calibSelect.value = item.label;
      refreshCalibrationUI();
      dom.guideDialog.close();
      dom.calibSelect.scrollIntoView({ block: "center", behavior: "smooth" });
      dom.calibSelect.focus();
      toast(
        state.running
          ? `Selected ${item.text} — click Record when ready`
          : `Selected ${item.text} — enable camera to record`,
      );
    },
  });
  state.speechListener = new SpeechListener({
    onPhrase: (spoken) => {
      addHistory(spoken, "Caller");
      toast(`Caller: ${spoken}`);
    },
    onError: (msg) => toast(msg),
    onStateChange: (active) => {
      if (!dom.micBtn) return;
      dom.micBtn.classList.toggle("is-active", active);
      dom.micBtn.setAttribute("aria-pressed", String(active));
      dom.micBtn.textContent = active ? "Listening…" : "Listen (Mic)";
    },
  });
  if (dom.micBtn && !SpeechListener.supported) {
    dom.micBtn.disabled = true;
    dom.micBtn.title = "Speech recognition is not supported in this browser";
  }
  applySettingsToUI();
  state.speechListener.setLanguage(settings.lang || "en");
  syncVocabularyUI();
  refreshCoachUI();
  wire();

  ensureAssets().catch((error) => {
    setStatus(dom.statusModel, "failed", "bad");
    dom.onboardNote.textContent = `Could not load the recognizer: ${error.message}`;
  });
}

init();

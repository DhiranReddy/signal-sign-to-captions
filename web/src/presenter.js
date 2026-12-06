const caption = document.getElementById("caption");
const state = document.getElementById("state");
const layoutBtn = document.getElementById("layout-btn");
const themeBtn = document.getElementById("theme-btn");
const smallerBtn = document.getElementById("smaller-btn");
const largerBtn = document.getElementById("larger-btn");
const fullscreenBtn = document.getElementById("fullscreen-btn");

const THEMES = [
  { id: "dark", label: "Theme: Obsidian" },
  { id: "light", label: "Theme: Light" },
  { id: "contrast", label: "Theme: Contrast" },
  { id: "transparent", label: "Theme: Clear" },
];
const LAYOUTS = [
  { id: "full", label: "Layout: Full" },
  { id: "ticker", label: "Layout: Ticker" },
];
let currentThemeIdx = 0;
let currentLayoutIdx = 0;
let currentScale = 1;

try {
  const savedTheme = localStorage.getItem("signal.presenter.theme");
  if (savedTheme) {
    const idx = THEMES.findIndex((t) => t.id === savedTheme);
    if (idx !== -1) currentThemeIdx = idx;
  }
  const savedLayout = localStorage.getItem("signal.presenter.layout");
  if (savedLayout) {
    const lIdx = LAYOUTS.findIndex((l) => l.id === savedLayout);
    if (lIdx !== -1) currentLayoutIdx = lIdx;
  }
  const savedScale = localStorage.getItem("signal.presenter.scale");
  if (savedScale) currentScale = parseFloat(savedScale) || 1;
} catch {}

function applyLayout() {
  const layout = LAYOUTS[currentLayoutIdx];
  document.body.dataset.layout = layout.id;
  if (layoutBtn) layoutBtn.textContent = layout.label;
  try {
    localStorage.setItem("signal.presenter.layout", layout.id);
  } catch {}
}

function applyTheme() {
  const theme = THEMES[currentThemeIdx];
  document.body.dataset.theme = theme.id;
  themeBtn.textContent = theme.label;
  try {
    localStorage.setItem("signal.presenter.theme", theme.id);
  } catch {}
}

function applyScale() {
  document.documentElement.style.setProperty("--font-scale", String(currentScale));
  try {
    localStorage.setItem("signal.presenter.scale", String(currentScale));
  } catch {}
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

applyTheme();
applyLayout();
applyScale();

layoutBtn?.addEventListener("click", () => {
  currentLayoutIdx = (currentLayoutIdx + 1) % LAYOUTS.length;
  applyLayout();
});

themeBtn.addEventListener("click", () => {
  currentThemeIdx = (currentThemeIdx + 1) % THEMES.length;
  applyTheme();
});

smallerBtn.addEventListener("click", () => {
  currentScale = Math.max(0.65, currentScale - 0.1);
  applyScale();
});

largerBtn.addEventListener("click", () => {
  currentScale = Math.min(1.6, currentScale + 0.1);
  applyScale();
});

fullscreenBtn.addEventListener("click", toggleFullscreen);

document.addEventListener("keydown", (e) => {
  if (e.key === "f" || e.key === "F") {
    toggleFullscreen();
  } else if (e.key === "l" || e.key === "L") {
    currentLayoutIdx = (currentLayoutIdx + 1) % LAYOUTS.length;
    applyLayout();
  } else if (e.key === "t" || e.key === "T") {
    currentThemeIdx = (currentThemeIdx + 1) % THEMES.length;
    applyTheme();
  } else if (e.key === "+" || e.key === "=") {
    currentScale = Math.min(1.6, currentScale + 0.1);
    applyScale();
  } else if (e.key === "-" || e.key === "_") {
    currentScale = Math.max(0.65, currentScale - 0.1);
    applyScale();
  }
});

function render({ text = "", live = "" } = {}) {
  caption.replaceChildren();
  const committed = text.trim();
  if (!committed && !live) {
    caption.className = "idle";
    caption.textContent = "Waiting for captions…";
    return;
  }
  caption.className = "";
  if (committed) caption.append(document.createTextNode(committed));
  if (live) {
    if (committed) caption.append(document.createTextNode(" "));
    const span = document.createElement("span");
    span.className = "live";
    span.textContent = live;
    caption.append(span);
  }
  caption.scrollTop = caption.scrollHeight;
}

const channel = new BroadcastChannel("signal-captions");
channel.onmessage = (event) => render(event.data);

window.addEventListener("beforeunload", () => channel.close());
setInterval(() => {
  const alive = window.opener && !window.opener.closed;
  state.textContent = alive ? "Connected" : "Disconnected";
}, 2000);

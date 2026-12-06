/**
 * Always-on-top Picture-in-Picture Captions & Captioned WebM Video Clip Recorder.
 *
 * Uses Document Picture-in-Picture (`documentPictureInPicture`) when supported
 * so live captions stay visible above video calls, plus an offscreen composite
 * canvas (`video + skeleton + lower-third captions`) recorded via MediaRecorder.
 */

export class FloatingCaptionWindow {
  constructor() {
    this.win = null;
    this.captionEl = null;
    this.statusEl = null;
  }

  static get supported() {
    return (
      typeof window !== "undefined" &&
      "documentPictureInPicture" in window &&
      typeof window.documentPictureInPicture?.requestWindow === "function"
    );
  }

  get isOpen() {
    return Boolean(this.win && !this.win.closed);
  }

  async open({ text = "", live = "" } = {}) {
    if (!FloatingCaptionWindow.supported) return false;
    if (this.isOpen) {
      this.win.focus();
      this.update({ text, live });
      return true;
    }

    const pipWin = await window.documentPictureInPicture.requestWindow({
      width: 680,
      height: 170,
    });
    this.win = pipWin;

    const doc = pipWin.document;
    doc.title = "Signal — Live Captions";
    const style = doc.createElement("style");
    style.textContent = `
      * { box-sizing: border-box; margin: 0; }
      html, body { height: 100%; }
      body {
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 8px;
        padding: 16px 22px;
        background: #03080b radial-gradient(75% 95% at 85% 10%, rgba(25, 63, 83, 0.45), transparent 70%);
        color: #f0f7fc;
        font-family: "Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif;
        overflow: hidden;
      }
      .cap {
        font-size: clamp(20px, 5vw, 34px);
        font-weight: 600;
        line-height: 1.22;
        letter-spacing: -0.02em;
        overflow-y: auto;
        max-height: 112px;
        scrollbar-width: none;
      }
      .cap::-webkit-scrollbar { display: none; }
      .cap.idle { font-size: 16px; font-weight: 400; color: #7993a0; }
      .live { color: #d6ffac; border-bottom: 2px solid rgba(214, 255, 172, 0.55); }
      .meta {
        display: flex;
        align-items: center;
        gap: 7px;
        font-family: ui-monospace, monospace;
        font-size: 10.5px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #7993a0;
      }
      .dot { width: 6px; height: 6px; border-radius: 50%; background: #d6ffac; }
    `;
    doc.head.append(style);

    const cap = doc.createElement("p");
    cap.className = "cap idle";
    const meta = doc.createElement("div");
    meta.className = "meta";
    const dot = doc.createElement("span");
    dot.className = "dot";
    const label = doc.createElement("span");
    label.textContent = "Signal PiP · On-device";
    meta.append(dot, label);
    doc.body.append(cap, meta);

    this.captionEl = cap;
    this.statusEl = label;
    pipWin.addEventListener("pagehide", () => {
      this.win = null;
      this.captionEl = null;
      this.statusEl = null;
    });

    this.update({ text, live });
    return true;
  }

  update({ text = "", live = "" } = {}) {
    if (!this.isOpen || !this.captionEl) return;
    const committed = text.trim();
    this.captionEl.replaceChildren();
    if (!committed && !live) {
      this.captionEl.className = "cap idle";
      this.captionEl.textContent = "Waiting for captions…";
      return;
    }
    this.captionEl.className = "cap";
    if (committed) this.captionEl.append(this.win.document.createTextNode(committed));
    if (live) {
      if (committed) this.captionEl.append(this.win.document.createTextNode(" "));
      const span = this.win.document.createElement("span");
      span.className = "live";
      span.textContent = live;
      this.captionEl.append(span);
    }
    this.captionEl.scrollTop = this.captionEl.scrollHeight;
  }

  close() {
    if (this.isOpen) this.win.close();
  }
}

export class CaptionedClipRecorder {
  constructor() {
    this.recorder = null;
    this.chunks = [];
    this.canvas = null;
    this.ctx = null;
    this.rafId = 0;
    this.recording = false;
  }

  static get supported() {
    return (
      typeof HTMLCanvasElement !== "undefined" &&
      "captureStream" in HTMLCanvasElement.prototype &&
      typeof MediaRecorder !== "undefined"
    );
  }

  start({ video, overlay, getMirror, getCaptionText }) {
    if (!CaptionedClipRecorder.supported || this.recording) return false;
    const width = overlay.width || video.videoWidth || 1280;
    const height = overlay.height || video.videoHeight || 720;

    this.canvas = document.createElement("canvas");
    this.canvas.width = width;
    this.canvas.height = height;
    this.ctx = this.canvas.getContext("2d");
    this.chunks = [];
    this.recording = true;

    const draw = () => {
      if (!this.recording) return;
      const ctx = this.ctx;
      ctx.save();
      ctx.clearRect(0, 0, width, height);
      if (getMirror()) {
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
      }
      if (video.readyState >= 2) {
        ctx.drawImage(video, 0, 0, width, height);
      }
      ctx.drawImage(overlay, 0, 0, width, height);
      ctx.restore();

      const text = (getCaptionText() || "").trim();
      if (text) {
        const padX = Math.round(width * 0.04);
        const boxH = Math.max(54, Math.round(height * 0.11));
        const boxY = height - boxH - 18;
        ctx.save();
        ctx.fillStyle = "rgba(3, 8, 11, 0.82)";
        ctx.beginPath();
        ctx.roundRect(padX, boxY, width - padX * 2, boxH, 12);
        ctx.fill();
        ctx.strokeStyle = "rgba(214, 255, 172, 0.72)";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = "#f0f7fc";
        ctx.font = `600 ${Math.max(18, Math.round(height * 0.036))}px sans-serif`;
        ctx.textBaseline = "middle";
        const snippet = text.length > 74 ? `…${text.slice(-73)}` : text;
        ctx.fillText(snippet, padX + 18, boxY + boxH / 2, width - padX * 2 - 36);
        ctx.restore();
      }
      this.rafId = requestAnimationFrame(draw);
    };
    draw();

    const stream = this.canvas.captureStream(30);
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    this.recorder = new MediaRecorder(stream, { mimeType });
    this.recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) this.chunks.push(e.data);
    };
    this.recorder.start(250);
    return true;
  }

  stopAndBuildBlob() {
    return new Promise((resolve) => {
      if (!this.recording || !this.recorder) {
        resolve(null);
        return;
      }
      this.recording = false;
      cancelAnimationFrame(this.rafId);
      const rec = this.recorder;
      rec.onstop = () => {
        const blob = new Blob(this.chunks, { type: rec.mimeType || "video/webm" });
        this.chunks = [];
        this.recorder = null;
        this.canvas = null;
        resolve(blob);
      };
      rec.stop();
    });
  }
}

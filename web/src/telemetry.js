/**
 * Live inference telemetry and adaptive frame-budget throttling.
 *
 * Keeps CPU and battery usage in check on lower-power devices by pacing
 * MediaPipe calls smoothly in Battery Saver mode or whenever smoothed
 * inference latency exceeds the realtime frame budget.
 */

export const PERF_AUTO = "auto";
export const PERF_FULL = "full";
export const PERF_ECO = "eco";

const VALID_MODES = new Set([PERF_AUTO, PERF_FULL, PERF_ECO]);

export function normalizePerfMode(mode) {
  return VALID_MODES.has(mode) ? mode : PERF_AUTO;
}

export class FrameBudgetMonitor {
  constructor({
    mode = PERF_AUTO,
    ecoIntervalMs = 66,
    adaptiveIntervalMs = 50,
    slowLatencyMs = 28,
  } = {}) {
    this.mode = normalizePerfMode(mode);
    this.ecoIntervalMs = ecoIntervalMs;
    this.adaptiveIntervalMs = adaptiveIntervalMs;
    this.slowLatencyMs = slowLatencyMs;
    this.frameTimes = [];
    this.avgLatencyMs = 0;
    this.hasSample = false;
    this.lastProcessedAt = -Infinity;
    this.throttled = false;
  }

  setMode(mode) {
    this.mode = normalizePerfMode(mode);
    if (this.mode !== PERF_AUTO) {
      this.throttled = false;
    }
    return this.mode;
  }

  get effectiveIntervalMs() {
    if (this.mode === PERF_ECO) return this.ecoIntervalMs;
    if (this.mode === PERF_AUTO && this.throttled) return this.adaptiveIntervalMs;
    return 0;
  }

  shouldProcess(now) {
    const interval = this.effectiveIntervalMs;
    if (interval <= 0 || !Number.isFinite(this.lastProcessedAt)) return true;
    return now - this.lastProcessedAt >= interval;
  }

  record(now, latencyMs) {
    const safeLatency = Math.max(0, Number(latencyMs) || 0);
    this.lastProcessedAt = now;
    this.frameTimes.push(now);
    while (this.frameTimes.length && now - this.frameTimes[0] > 1000) {
      this.frameTimes.shift();
    }

    if (!this.hasSample) {
      this.avgLatencyMs = safeLatency;
      this.hasSample = true;
    } else {
      this.avgLatencyMs = 0.2 * safeLatency + 0.8 * this.avgLatencyMs;
    }

    if (this.mode === PERF_AUTO) {
      if (!this.throttled && this.avgLatencyMs > this.slowLatencyMs) {
        this.throttled = true;
      } else if (this.throttled && this.avgLatencyMs < this.slowLatencyMs * 0.72) {
        this.throttled = false;
      }
    } else {
      this.throttled = false;
    }

    return this.snapshot();
  }

  snapshot() {
    return {
      fps: this.frameTimes.length,
      avgLatencyMs: this.avgLatencyMs,
      hasSample: this.hasSample,
      mode: this.mode,
      throttled: this.throttled,
      effectiveIntervalMs: this.effectiveIntervalMs,
    };
  }

  reset() {
    this.frameTimes.length = 0;
    this.avgLatencyMs = 0;
    this.hasSample = false;
    this.lastProcessedAt = -Infinity;
    this.throttled = false;
  }
}

export function formatTelemetryPill(snap) {
  const fps = snap?.fps ?? 0;
  if (!snap?.hasSample) return `${fps} fps`;
  const ms = Math.max(1, Math.round(snap.avgLatencyMs));
  if (snap.mode === PERF_ECO) return `${fps} fps · eco`;
  if (snap.throttled) return `${fps} fps · ${ms} ms · paced`;
  return `${fps} fps · ${ms} ms`;
}

export function formatTelemetryStatus(snap) {
  if (!snap?.hasSample) {
    return { text: snap?.mode === PERF_ECO ? "eco (15 fps cap)" : "ready", kind: "" };
  }
  const ms = snap.avgLatencyMs < 10 ? snap.avgLatencyMs.toFixed(1) : String(Math.round(snap.avgLatencyMs));
  if (snap.mode === PERF_ECO) {
    return { text: `${ms} ms (eco 15 fps)`, kind: "ok" };
  }
  if (snap.throttled) {
    return { text: `${ms} ms · paced (auto)`, kind: "warn" };
  }
  return { text: `${ms} ms (${snap.mode})`, kind: "ok" };
}

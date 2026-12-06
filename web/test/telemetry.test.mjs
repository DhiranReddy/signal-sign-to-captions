import assert from "node:assert/strict";
import { test } from "node:test";
import {
  FrameBudgetMonitor,
  PERF_AUTO,
  PERF_ECO,
  PERF_FULL,
  formatTelemetryPill,
  formatTelemetryStatus,
} from "../src/telemetry.js";

test("FrameBudgetMonitor paces Eco mode and always processes Full mode", () => {
  const mon = new FrameBudgetMonitor({ mode: PERF_ECO, ecoIntervalMs: 66 });
  assert.equal(mon.shouldProcess(1000), true);
  mon.record(1000, 6);
  assert.equal(mon.shouldProcess(1033), false);
  assert.equal(mon.shouldProcess(1066), true);

  mon.setMode(PERF_FULL);
  mon.record(1066, 40);
  assert.equal(mon.shouldProcess(1070), true);
  assert.equal(mon.throttled, false);
});

test("FrameBudgetMonitor auto-throttles on slow frames and recovers with hysteresis", () => {
  const mon = new FrameBudgetMonitor({
    mode: PERF_AUTO,
    slowLatencyMs: 25,
    adaptiveIntervalMs: 50,
  });

  // Warm up with slow frames until EMA crosses 25ms.
  let snap = null;
  for (let i = 0; i < 6; i++) {
    snap = mon.record(i * 40, 34);
  }
  assert.equal(snap.throttled, true);
  assert.equal(mon.shouldProcess(210), false);
  assert.equal(mon.shouldProcess(255), true);

  // Fast frames eventually relax the throttle cleanly.
  for (let i = 0; i < 12; i++) {
    snap = mon.record(300 + i * 55, 5);
  }
  assert.equal(snap.throttled, false);
  assert.equal(mon.shouldProcess(920), true);
});

test("formatTelemetryPill and formatTelemetryStatus describe latency and modes cleanly", () => {
  assert.equal(
    formatTelemetryPill({ fps: 30, avgLatencyMs: 5.4, hasSample: true, mode: PERF_AUTO, throttled: false }),
    "30 fps · 5 ms",
  );
  assert.equal(
    formatTelemetryPill({ fps: 15, avgLatencyMs: 7.2, hasSample: true, mode: PERF_ECO, throttled: false }),
    "15 fps · eco",
  );
  assert.equal(
    formatTelemetryPill({ fps: 19, avgLatencyMs: 31.8, hasSample: true, mode: PERF_AUTO, throttled: true }),
    "19 fps · 32 ms · paced",
  );

  const slowStatus = formatTelemetryStatus({
    fps: 19,
    avgLatencyMs: 31.8,
    hasSample: true,
    mode: PERF_AUTO,
    throttled: true,
  });
  assert.equal(slowStatus.kind, "warn");
  assert.match(slowStatus.text, /paced/);
});

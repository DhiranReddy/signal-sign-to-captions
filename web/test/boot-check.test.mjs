/**
 * The boot watchdog must only blame a failed boot: a module that started but
 * is still downloading gets a neutral note, and the note is restored on ready.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(new URL("../src/boot-check.js", import.meta.url), "utf8");

function run({ booted }) {
  const el = (text) => ({ innerHTML: text, get textContent() { return this.innerHTML; }, set textContent(v) { this.innerHTML = v; } });
  const nodes = {
    "onboard-note": el("Works in Chrome."),
    "start-btn": { disabled: false },
    "status-model": el("loading…"),
  };
  const timers = [];
  const window = { addEventListener() {}, signalBooted: booted };
  new Function("window", "document", "location", "setTimeout", source)(
    window,
    { getElementById: (id) => nodes[id] },
    { protocol: "https:" },
    (fn) => timers.push(fn),
  );
  timers.forEach((fn) => fn());
  return { nodes, window };
}

test("a module that never booted is reported as a failure", () => {
  const { nodes } = run({ booted: false });
  assert.match(nodes["onboard-note"].innerHTML, /did not start/);
  assert.equal(nodes["start-btn"].disabled, true);
});

test("a booted but slow load gets a neutral note, and ready restores the original", () => {
  const { nodes, window } = run({ booted: true });
  assert.match(nodes["onboard-note"].textContent, /^Still downloading/);
  assert.equal(nodes["start-btn"].disabled, false);
  window.signalRestoreNote();
  assert.equal(nodes["onboard-note"].innerHTML, "Works in Chrome.");
});

import test from "node:test";
import assert from "node:assert/strict";

const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
  clear: () => store.clear(),
};

const { SessionStore, buildTranscriptDownload } = await import("../src/session.js");

test("SessionStore persists, restores, and clears transcript state", () => {
  store.clear();
  const s = new SessionStore();
  assert.equal(s.load(), null);

  s.save({
    transcript: "Hello world",
    entries: [
      { word: "Hello", time: "10:00:00", timestampMs: 1000 },
      { word: "Sure, I hear you", time: "10:00:02", timestampMs: 3000, speaker: "Caller" },
    ],
    sessionStartTime: 1000,
  });

  const restored = new SessionStore().load();
  assert.equal(restored.transcript, "Hello world");
  assert.equal(restored.entries.length, 2);
  assert.equal(restored.entries[1].speaker, "Caller");

  s.clear();
  assert.equal(new SessionStore().load(), null);
});

test("buildTranscriptDownload labels Caller replies cleanly in VTT, SRT, and TXT", () => {
  const entries = [
    { word: "Hello", time: "10:00:00", timestampMs: 1000 },
    { word: "Hi there", time: "10:00:02", timestampMs: 3000, speaker: "Caller" },
  ];

  const vtt = buildTranscriptDownload("vtt", "Hello", entries, 1000);
  assert.match(vtt.content, /^WEBVTT/);
  assert.match(vtt.content, /\[Caller\] Hi there/);

  const srt = buildTranscriptDownload("srt", "Hello", entries, 1000);
  assert.match(srt.content, /00:00:02,000 --> 00:00:04,000/);

  const txt = buildTranscriptDownload("txt", "Hello", entries, 1000);
  assert.match(txt.content, /\[Caller\] Hi there/);
});

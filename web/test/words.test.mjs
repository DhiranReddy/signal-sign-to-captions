import test from "node:test";
import assert from "node:assert/strict";
import { WordProcessor, SpellCorrector } from "../src/words.js";

const SAMPLE_WORDS = [
  "the", "you", "i", "to", "a", "and", "hello", "help", "water", "please",
  "yes", "no", "good", "meet", "look", "will", "call", "all", "food", "book",
];

test("SpellCorrector corrects common typos", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  assert.equal(corrector.correct("helpp"), "help");
  assert.equal(corrector.correct("watr"), "water");
  assert.equal(corrector.correct("pleas"), "please");
});

test("SpellCorrector leaves numbers untouched (does not convert digits to 'i')", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  assert.equal(corrector.correct("10"), "10");
  assert.equal(corrector.correct("12"), "12");
  assert.equal(corrector.correct("42"), "42");
  assert.equal(corrector.correct("99"), "99");
  assert.equal(corrector.correct("2026"), "2026");
});

test("WordProcessor buffers letters and auto-spaces on idle", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200, smartCase: false });

  wp.addGesture("H", "letter");
  wp.addGesture("E", "letter");
  wp.addGesture("L", "letter");
  wp.addGesture("P", "letter");

  assert.equal(wp.buffer, "HELP");
  assert.equal(wp.transcript, "");
  assert.equal(wp.displayTranscript, "HELP");

  // Before pause timeout, onIdle does not commit
  assert.equal(wp.onIdle(100), false);
  assert.equal(wp.buffer, "HELP");

  // After pause timeout, onIdle commits & spell-checks
  assert.equal(wp.onIdle(350), true);
  assert.equal(wp.buffer, "");
  assert.equal(wp.transcript, "help");
});

test("WordProcessor correctly handles double letters in words", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200, smartCase: false });

  wp.addGesture("H", "letter");
  wp.addGesture("E", "letter");
  wp.addGesture("L", "letter");
  wp.addGesture("L", "letter");
  wp.addGesture("O", "letter");

  assert.equal(wp.buffer, "HELLO");
  wp.flush();
  assert.equal(wp.transcript, "hello");
});

test("WordProcessor smart-cases sentences, 'I', and punctuation", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200, smartCase: true });

  // First word is capitalized
  wp.addGesture("H", "letter");
  wp.addGesture("E", "letter");
  wp.addGesture("L", "letter");
  wp.addGesture("P", "letter");
  wp.flush();
  assert.equal(wp.transcript, "Help");

  // Punctuation attaches and follows with space
  wp.addPunctuation("!");
  assert.equal(wp.transcript, "Help! ");

  // Next sentence starter is capitalized
  wp.addGesture("Y", "letter");
  wp.addGesture("E", "letter");
  wp.addGesture("S", "letter");
  wp.flush();
  assert.equal(wp.transcript, "Help! Yes");

  // Word 'i' is capitalized as 'I'
  wp.addPunctuation(".");
  wp.addGesture("I", "letter");
  wp.flush();
  assert.equal(wp.transcript, "Help! Yes. I");
});

test("WordProcessor preserves numbers verbatim", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200 });

  wp.addGesture("4", "number");
  wp.addGesture("2", "number");
  wp.flush();

  assert.equal(wp.transcript, "42");
});

test("WordProcessor supports undo", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200 });

  wp.addGesture("H", "letter");
  wp.addGesture("I", "letter");
  assert.equal(wp.buffer, "HI");

  assert.equal(wp.undo(), true);
  assert.equal(wp.buffer, "H");

  assert.equal(wp.undo(), true);
  assert.equal(wp.buffer, "");

  assert.equal(wp.undo(), false);
});

test("SpellCorrector.suggest and WordProcessor.completeBuffer provide fast autocomplete", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200, smartCase: true });

  wp.addGesture("H", "letter");
  wp.addGesture("E", "letter");
  assert.deepEqual(wp.suggestions, ["hello", "help"]);

  assert.equal(wp.completeBuffer("hello"), true);
  assert.equal(wp.buffer, "");
  assert.equal(wp.transcript, "Hello");
  assert.equal(wp.lastCommitted, "hello");

  // Supports undo back to raw buffer
  assert.equal(wp.undo(), true);
  assert.equal(wp.buffer, "HE");
  assert.equal(wp.transcript, "");
});

test("WordProcessor provides context-aware next-word bigram suggestions", () => {
  const corrector = new SpellCorrector(SAMPLE_WORDS);
  const wp = new WordProcessor(corrector, { pauseMs: 200, smartCase: true });

  wp.addGesture("Thank", "phrase");
  assert.deepEqual(wp.suggestions.slice(0, 2), ["you", "everyone"]);

  // Single letter prefix filters bigram predictions first
  wp.addGesture("E", "letter");
  assert.deepEqual(wp.suggestions, ["everyone"]);

  // Accepting suggestion commits fluently and clears buffer
  assert.equal(wp.completeBuffer("everyone"), true);
  assert.equal(wp.transcript, "Thank everyone");

  // Terminal punctuation clears prior-word bigram suggestions
  wp.addPunctuation(".");
  assert.deepEqual(wp.suggestions, []);
});

test("WordProcessor: a sign in view restarts the pause, so slow signing isn't split", () => {
  const wp = new WordProcessor(null, { pauseMs: 200, smartCase: false });
  wp.addGesture("C", "letter");
  wp.onIdle(0);            // between signs
  wp.setPreview("A");      // next letter held for a long time, not yet typed
  assert.equal(wp.onIdle(300), false);  // a fresh between-sign gap, not 300 ms of idle
  assert.equal(wp.buffer, "C");
});

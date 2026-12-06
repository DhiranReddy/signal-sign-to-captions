import test from "node:test";
import assert from "node:assert/strict";
import { LANGUAGES, translatePhrase, translateText } from "../src/translate.js";

test("translatePhrase translates core signs offline and keeps unknown words untouched", () => {
  assert.equal(translatePhrase("Hello", "en"), "Hello");
  assert.equal(translatePhrase("Thank you", "es"), "Gracias");
  assert.equal(translatePhrase("Please", "fr"), "S'il vous plaît");
  assert.equal(translatePhrase("Water", "de"), "Wasser");
  assert.equal(translatePhrase("Help", "hi"), "मदद");
  assert.equal(translatePhrase("More", "ja"), "もっと");
  assert.equal(translatePhrase("Can you hear me?", "es"), "¿Me escuchas?");
  assert.equal(translatePhrase("XYZCustom", "es"), "XYZCustom");
  assert.ok(Object.keys(LANGUAGES).includes("hi"));
});

test("translateText gracefully falls back offline and uses on-device Translator when present", async () => {
  assert.equal(await translateText("Hello", "fr"), "Bonjour");
  assert.equal(await translateText("Custom name", "es"), "Custom name");

  // Mock browser Translator API
  globalThis.Translator = {
    create: async () => ({
      translate: async (txt) => `[es:${txt}]`,
    }),
  };
  try {
    assert.equal(await translateText("Meeting starts now", "es"), "[es:Meeting starts now]");
  } finally {
    delete globalThis.Translator;
  }
});

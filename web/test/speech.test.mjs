import assert from "node:assert/strict";
import { test } from "node:test";
import { Speaker } from "../src/speech.js";

function createFakeSpeechEnv({ voices = [] } = {}) {
  const spoken = [];
  let canceled = 0;
  let clock = 1000;
  const synth = {
    getVoices: () => voices,
    speak(utterance) {
      spoken.push(utterance);
    },
    cancel() {
      canceled += 1;
    },
    addEventListener() {},
  };
  const speaker = new Speaker({
    synth,
    createUtterance: (text) => ({ text, voice: null, lang: "", rate: 1, pitch: 1, volume: 1 }),
    now: () => clock,
    repeatCooldownMs: 1500,
    maxPending: 2,
  });
  return {
    speaker,
    spoken,
    getCanceled: () => canceled,
    advance: (ms) => {
      clock += ms;
    },
  };
}

test("Speaker deduplicates rapid repeat commits and skips punctuation-only text", () => {
  const env = createFakeSpeechEnv();
  env.speaker.enabled = true;

  assert.equal(env.speaker.speak("..."), false);
  assert.equal(env.speaker.speak("  Water  "), true);
  assert.equal(env.speaker.speak("water"), false);

  env.advance(1600);
  assert.equal(env.speaker.speak("water"), true);
  assert.deepEqual(
    env.spoken.map((u) => u.text),
    ["Water", "water"],
  );
});

test("Speaker caps queued backlog and sets lang fallback before voices load", () => {
  const env = createFakeSpeechEnv();
  env.speaker.enabled = true;
  env.speaker.setLanguage("es");

  assert.equal(env.speaker.speak("Hola"), true);
  assert.equal(env.spoken[0].lang, "es");
  assert.equal(env.speaker.speak("Agua"), true);
  assert.equal(env.getCanceled(), 0);

  // Third pending utterance clears stale backlog rather than lagging.
  assert.equal(env.speaker.speak("Ayuda"), true);
  assert.equal(env.getCanceled(), 1);
  assert.equal(env.speaker.pendingCount, 1);

  env.spoken[2].onend();
  assert.equal(env.speaker.pendingCount, 0);
});

test("Speaker.say and testVoice use active language preview and bypass cooldown", () => {
  const env = createFakeSpeechEnv({
    voices: [
      { voiceURI: "v-en", lang: "en-US", localService: true },
      { voiceURI: "v-fr", lang: "fr-FR", localService: true },
    ],
  });
  env.speaker.enabled = true;
  env.speaker.setLanguage("fr");
  assert.equal(env.speaker.testVoice(), true);
  assert.equal(env.spoken[0].voice.voiceURI, "v-fr");
  assert.match(env.spoken[0].text, /Signal/);

  // Explicit say() works immediately even when speak() is disabled or on cooldown.
  env.speaker.enabled = false;
  assert.equal(env.speaker.say("Bonjour"), true);
  assert.equal(env.spoken[1].text, "Bonjour");
});

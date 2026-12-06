/**
 * Speaking the captions aloud.
 *
 * The point of the app is being understood by people who are not reading a
 * screen, so committed words can be voiced through the Web Speech API. Voices
 * load asynchronously and some platforms report none at all, so every path here
 * degrades to silence rather than throwing.
 */

const defaultSynth = () =>
  typeof window !== "undefined" && "speechSynthesis" in window
    ? window.speechSynthesis
    : null;

const PREVIEW_BY_LANG = {
  en: "Signal gesture speech preview.",
  es: "Vista previa de voz en Signal.",
  fr: "Aperçu vocal dans Signal.",
  de: "Sprachvorschau in Signal.",
  hi: "सिग्नल आवाज़ पूर्वावलोकन।",
  ja: "シグナルの音声プレビューです。",
};

const clamp = (value, min, max, fallback) => {
  const n = Number(value);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
};

export class Speaker {
  constructor({
    synth = defaultSynth(),
    createUtterance = null,
    now = () => Date.now(),
    repeatCooldownMs = 1500,
    maxPending = 3,
  } = {}) {
    this._synth = synth;
    this._createUtterance =
      createUtterance ||
      ((text) => new SpeechSynthesisUtterance(text));
    this._now = now;
    this.repeatCooldownMs = repeatCooldownMs;
    this.maxPending = maxPending;

    this.enabled = false;
    this.voiceURI = null;
    this.lang = "en";
    this.rate = 1;
    this.pitch = 1;
    this.volume = 1;
    this.allVoices = [];
    this.voices = [];
    this.onVoicesChanged = null;
    this.pendingCount = 0;
    this._lastSpokenKey = "";
    this._lastSpokenAt = -Infinity;
    this.#loadVoices();
  }

  static get supported() {
    return (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      typeof SpeechSynthesisUtterance !== "undefined"
    );
  }

  get available() {
    return Boolean(this._synth);
  }

  setLanguage(lang) {
    this.lang = (lang || "en").toLowerCase();
    this.#rankVoices();
  }

  #rankVoices() {
    if (!this.allVoices.length) {
      this.voices = [];
      return;
    }
    const prefix = this.lang.toLowerCase();
    const matching = this.allVoices.filter((v) => v.lang.toLowerCase().startsWith(prefix));
    const others = this.allVoices.filter((v) => !v.lang.toLowerCase().startsWith(prefix));
    const sortByLocal = (a, b) => Number(b.localService) - Number(a.localService);
    this.voices = [...matching.sort(sortByLocal), ...others.sort(sortByLocal)];
  }

  #loadVoices() {
    const synth = this._synth;
    if (!synth || typeof synth.getVoices !== "function") return;
    const read = () => {
      const all = synth.getVoices() || [];
      if (!all.length) return;
      this.allVoices = all;
      this.#rankVoices();
      this.onVoicesChanged?.(this.voices);
    };
    read();
    synth.addEventListener?.("voiceschanged", read);
  }

  get voice() {
    const picked = this.voices.find((v) => v.voiceURI === this.voiceURI);
    if (picked && (this.lang === "en" || picked.lang.toLowerCase().startsWith(this.lang.toLowerCase()))) {
      return picked;
    }
    return this.voices.find((v) => v.lang.toLowerCase().startsWith(this.lang.toLowerCase())) || picked || this.voices[0] || null;
  }

  /**
   * Queue a committed phrase aloud while deduplicating jitter repeats and
   * preventing stale utterances from backing up the speech queue.
   */
  speak(text) {
    if (!this.enabled) return false;
    return this.#enqueue(text, { bypassCooldown: false });
  }

  #enqueue(text, { bypassCooldown = false } = {}) {
    const synth = this._synth;
    if (!synth || typeof synth.speak !== "function") return false;

    const clean = typeof text === "string" ? text.replace(/\s+/g, " ").trim() : "";
    if (!clean || !/[\p{L}\p{N}]/u.test(clean)) return false;

    const now = this._now();
    const key = clean.toLowerCase();
    if (
      !bypassCooldown &&
      key === this._lastSpokenKey &&
      now - this._lastSpokenAt < this.repeatCooldownMs
    ) {
      return false;
    }

    if (this.pendingCount >= this.maxPending && typeof synth.cancel === "function") {
      synth.cancel();
      this.pendingCount = 0;
    }

    let utterance;
    try {
      utterance = this._createUtterance(clean);
    } catch {
      return false;
    }
    if (!utterance) return false;

    const voice = this.voice;
    if (voice) {
      utterance.voice = voice;
    }
    utterance.lang = voice?.lang || this.lang || "en";
    utterance.rate = clamp(this.rate, 0.5, 2, 1);
    utterance.pitch = clamp(this.pitch, 0.5, 2, 1);
    utterance.volume = clamp(this.volume, 0, 1, 1);

    const settle = () => {
      if (this.pendingCount > 0) this.pendingCount -= 1;
    };
    utterance.onend = settle;
    utterance.onerror = settle;

    try {
      this.pendingCount += 1;
      synth.speak(utterance);
      this._lastSpokenKey = key;
      this._lastSpokenAt = now;
      return true;
    } catch {
      settle();
      /* Autoplay policy or a busy engine — silence is an acceptable fallback. */
      return false;
    }
  }

  /** Preview current voice using the active language's greeting. */
  testVoice() {
    const prefix = (this.lang || "en").split("-")[0].toLowerCase();
    return this.say(PREVIEW_BY_LANG[prefix] || PREVIEW_BY_LANG.en);
  }

  /** Read the whole transcript back, replacing anything already queued. */
  say(text) {
    if (!this._synth) return false;
    this.stop();
    return this.#enqueue(text, { bypassCooldown: true });
  }

  stop() {
    if (this._synth && typeof this._synth.cancel === "function") {
      this._synth.cancel();
    }
    this.pendingCount = 0;
    this._lastSpokenKey = "";
    this._lastSpokenAt = -Infinity;
  }
}

/**
 * Speaking the captions aloud.
 *
 * The point of the app is being understood by people who are not reading a
 * screen, so committed words can be voiced through the Web Speech API. Voices
 * load asynchronously and some platforms report none at all, so every path here
 * degrades to silence rather than throwing.
 */

const synth = window.speechSynthesis;

export class Speaker {
  constructor() {
    this.enabled = false;
    this.voiceURI = null;
    this.lang = "en";
    this.rate = 1;
    this.pitch = 1;
    this.volume = 1;
    this.allVoices = [];
    this.voices = [];
    this.onVoicesChanged = null;
    this.#loadVoices();
  }

  static get supported() {
    return typeof window !== "undefined" && "speechSynthesis" in window;
  }

  setLanguage(lang) {
    this.lang = lang || "en";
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
    if (!Speaker.supported) return;
    const read = () => {
      const all = synth.getVoices();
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
   * Queue a phrase. Short fingerspelled words arrive one at a time, so this is
   * additive rather than interrupting — cancelling on every word would clip
   * most of them before they were audible.
   */
  speak(text) {
    if (!this.enabled || !Speaker.supported || !text?.trim()) return;
    const utterance = new SpeechSynthesisUtterance(text.trim());
    const voice = this.voice;
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    }
    utterance.rate = this.rate;
    utterance.pitch = this.pitch;
    utterance.volume = this.volume;
    try {
      synth.speak(utterance);
    } catch {
      /* Autoplay policy or a busy engine — silence is an acceptable fallback. */
    }
  }

  /** Preview current voice with a short greeting. */
  testVoice() {
    this.say("Signal gesture speech preview.");
  }

  /** Read the whole transcript back, replacing anything already queued. */
  say(text) {
    if (!Speaker.supported || !text?.trim()) return;
    this.stop();
    const wasEnabled = this.enabled;
    this.enabled = true;
    this.speak(text);
    this.enabled = wasEnabled;
  }

  stop() {
    if (Speaker.supported) synth.cancel();
  }
}

/**
 * Fingerspelling buffer: auto-space on pause, spell-correct on commit.
 *
 * Ported from src/word_processor.py with one deliberate change — the Python
 * version counts frames (PAUSE_FRAMES = 22), so its pause window is ~1.5s on a
 * 15fps laptop and ~0.35s on a 60fps machine. Here everything is milliseconds,
 * so behaviour is identical on every device.
 */

const PAUSE_MS = 730;
const MIN_WORD_LENGTH = 2;
const ALPHABET = "abcdefghijklmnopqrstuvwxyz";

const NEXT_WORD_BIGRAMS = {
  thank: ["you", "everyone", "goodness"],
  thanks: ["everyone", "again", "for waiting"],
  please: ["wait", "mute", "repeat", "help"],
  hello: ["everyone", "there", "all"],
  hi: ["everyone", "there", "all"],
  i: ["need", "have", "agree", "understand"],
  "i'm": ["fine", "sorry", "ready", "here"],
  can: ["you", "we", "someone", "help"],
  how: ["are", "about", "many", "much"],
  are: ["you", "we", "they"],
  you: ["can", "need", "too", "later"],
  good: ["morning", "afternoon", "idea", "luck"],
  need: ["help", "water", "time", "more"],
  one: ["moment", "minute", "more", "second"],
  no: ["problem", "worries", "thanks", "way"],
  yes: ["please", "definitely", "thanks", "i"],
  nice: ["to meet you", "work", "job"],
  have: ["a question", "time", "water"],
  my: ["name", "question", "turn"],
  name: ["is"],
  sorry: ["about", "for", "everyone"],
  what: ["is", "time", "about"],
  where: ["are", "is", "can"],
  stop: ["please", "now", "here"],
  more: ["time", "please", "water", "help"],
};

/** Extract the last non-punctuation alphabetic word when sentence isn't terminated. */
function trailingWord(transcript) {
  const trimmed = (transcript || "").trimEnd();
  if (!trimmed || /[.!?]$/.test(trimmed)) return "";
  const match = trimmed.match(/([a-z']+)$/i);
  return match ? match[1].toLowerCase() : "";
}

/** Norvig-style corrector over a rank-ordered frequency list. */
export class SpellCorrector {
  constructor(words) {
    this.rank = new Map();
    this.words = [];
    this.prefixIndex = new Map();
    words.forEach((word, index) => {
      if (!this.rank.has(word)) {
        this.rank.set(word, index);
        this.words.push(word);
        if (word.length >= 2) {
          const p2 = word.slice(0, 2);
          let bucket = this.prefixIndex.get(p2);
          if (!bucket) {
            bucket = [];
            this.prefixIndex.set(p2, bucket);
          }
          bucket.push(word);
        }
      }
    });
  }

  /** Suggest top frequency-ranked completions, or context-aware next-word predictions. */
  suggest(prefix, limit = 4, prevWord = "") {
    if (prefix && /\d/.test(prefix)) return [];
    const lower = (prefix || "").toLowerCase();
    const bigrams = prevWord ? (NEXT_WORD_BIGRAMS[prevWord.toLowerCase()] || []) : [];

    if (!lower) {
      return bigrams.slice(0, limit);
    }

    const out = [];
    const seen = new Set();
    for (const next of bigrams) {
      if (next.startsWith(lower) && next !== lower && !seen.has(next)) {
        seen.add(next);
        out.push(next);
        if (out.length >= limit) return out;
      }
    }

    if (lower.length < 2) return out;
    const bucket = this.prefixIndex.get(lower.slice(0, 2));
    if (!bucket) return out;

    for (const w of bucket) {
      if (w.startsWith(lower) && !seen.has(w)) {
        seen.add(w);
        out.push(w);
        if (out.length >= limit) break;
      }
    }
    return out;
  }

  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Could not load wordlist (${response.status}) from ${url}`);
    }
    return new SpellCorrector(await response.json());
  }

  has(word) {
    return this.rank.has(word);
  }

  #edits1(word) {
    const out = new Set();
    for (let i = 0; i <= word.length; i += 1) {
      const left = word.slice(0, i);
      const right = word.slice(i);
      if (right) out.add(left + right.slice(1));
      if (right.length > 1) out.add(left + right[1] + right[0] + right.slice(2));
      for (const c of ALPHABET) {
        if (right) out.add(left + c + right.slice(1));
        out.add(left + c + right);
      }
    }
    out.delete(word);
    return out;
  }

  #best(candidates) {
    let winner = null;
    let bestRank = Infinity;
    for (const candidate of candidates) {
      const rank = this.rank.get(candidate);
      if (rank !== undefined && rank < bestRank) {
        winner = candidate;
        bestRank = rank;
      }
    }
    return winner;
  }

  correct(word) {
    if (!word) return "";
    // Never spell-correct pure numbers, digit sequences, or alphanumeric codes
    if (/\d/.test(word)) return word;

    const lower = word.toLowerCase();
    if (lower.length < MIN_WORD_LENGTH || this.has(lower)) return lower;

    const one = this.#edits1(lower);
    const near = this.#best(one);
    if (near) return near;

    // Distance 2 — only worth the work for short buffers.
    if (lower.length <= 7) {
      const two = new Set();
      for (const candidate of one) {
        for (const deeper of this.#edits1(candidate)) {
          if (this.has(deeper)) two.add(deeper);
        }
      }
      const far = this.#best(two);
      if (far) return far;
    }
    return lower;
  }
}

const UNDO_DEPTH = 60;

export class WordProcessor {
  constructor(corrector, { pauseMs = PAUSE_MS, smartCase = true } = {}) {
    this.corrector = corrector;
    this.pauseMs = pauseMs;
    this.smartCase = smartCase;
    this.transcript = "";
    this.buffer = "";
    this.preview = "";
    this.lastCorrection = "";
    this.idleSince = null;
    this.history = [];
    /** Set by flush() so the UI can speak or log only newly committed words. */
    this.lastCommitted = "";
  }

  /** Snapshot before any destructive edit so undo can step back one action. */
  #snapshot() {
    this.history.push({ transcript: this.transcript, buffer: this.buffer });
    if (this.history.length > UNDO_DEPTH) this.history.shift();
  }

  undo() {
    const previous = this.history.pop();
    if (!previous) return false;
    this.transcript = previous.transcript;
    this.buffer = previous.buffer;
    this.lastCorrection = "";
    this.idleSince = null;
    return true;
  }

  get canUndo() {
    return this.history.length > 0;
  }

  get displayTranscript() {
    return this.buffer ? `${this.transcript}${this.buffer}` : this.transcript;
  }

  get suggestions() {
    if (!this.corrector) return [];
    const prevWord = trailingWord(this.transcript);
    return this.corrector.suggest(this.buffer, 4, prevWord);
  }

  /** A sign is in view (held, not yet typed): the auto-space pause starts over. */
  setPreview(text) {
    this.preview = text || "";
    this.idleSince = null;
  }

  clearPreview() {
    this.preview = "";
  }

  /**
   * Called every frame in which no gesture is being held.
   * @param {number} now high-resolution timestamp in ms
   * @returns {boolean} true when the buffer was committed
   */
  onIdle(now) {
    if (!this.buffer) {
      this.idleSince = null;
      return false;
    }
    if (this.idleSince === null) {
      this.idleSince = now;
      return false;
    }
    if (now - this.idleSince >= this.pauseMs) {
      this.flush();
      return true;
    }
    return false;
  }

  addGesture(text, category) {
    this.idleSince = null;
    this.lastCommitted = "";
    const isChar = category === "letter" || category === "number"
      || (text.length === 1 && /[a-z0-9]/i.test(text));

    this.#snapshot();
    if (isChar) {
      this.buffer += /[a-z]/i.test(text) ? text.toUpperCase() : text;
      return;
    }
    this.#flushInternal();
    this.#append(text);
    this.lastCommitted = text;
  }

  flush() {
    if (!this.buffer) return;
    this.#snapshot();
    this.#flushInternal();
  }

  /** Replace the live fingerspelling buffer with a chosen autocomplete word. */
  completeBuffer(word) {
    if (!word) return false;
    this.#snapshot();
    const clean = word.trim();
    this.lastCorrection = "";
    this.#append(clean);
    this.lastCommitted = clean;
    this.buffer = "";
    this.idleSince = null;
    this.preview = "";
    return true;
  }

  #flushInternal() {
    if (!this.buffer) return;
    const raw = this.buffer;
    const corrected = this.corrector ? this.corrector.correct(raw) : raw.toLowerCase();
    this.lastCorrection = corrected.toLowerCase() !== raw.toLowerCase() ? corrected : "";
    this.#append(corrected);
    this.lastCommitted = corrected;
    this.buffer = "";
    this.idleSince = null;
  }

  #formatWord(word) {
    if (!word || !this.smartCase) return word;
    if (/^\d+$/.test(word)) return word;

    const lower = word.toLowerCase();
    if (lower === "i") return "I";
    if (lower === "i'm") return "I'm";
    if (lower === "i've") return "I've";
    if (lower === "i'll") return "I'll";
    if (lower === "i'd") return "I'd";

    const isSentenceStart = !this.transcript.trim() || /[.!?]\s*$/.test(this.transcript);
    if (isSentenceStart && word.length > 0) {
      return word.charAt(0).toUpperCase() + word.slice(1);
    }
    return word;
  }

  #append(word) {
    if (!word) return;
    const formatted = this.#formatWord(word);
    if (this.transcript && !this.transcript.endsWith(" ")) this.transcript += " ";
    this.transcript += formatted;
  }

  addPunctuation(mark) {
    this.#snapshot();
    this.#flushInternal();
    if (!this.transcript.trim()) return;
    this.transcript = this.transcript.replace(/\s+$/, "") + mark + " ";
  }

  addSpace() {
    this.#snapshot();
    this.#flushInternal();
    if (this.transcript && !this.transcript.endsWith(" ")) this.transcript += " ";
  }

  backspace() {
    if (!this.buffer && !this.transcript) return;
    this.#snapshot();
    if (this.buffer) this.buffer = this.buffer.slice(0, -1);
    else this.transcript = this.transcript.slice(0, -1);
  }

  clear() {
    if (this.transcript || this.buffer) this.#snapshot();
    this.transcript = "";
    this.buffer = "";
    this.preview = "";
    this.lastCorrection = "";
    this.lastCommitted = "";
    this.idleSince = null;
  }
}

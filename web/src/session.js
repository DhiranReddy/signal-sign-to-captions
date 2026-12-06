/**
 * Session persistence, two-way hearing speech recognition, and transcript exports.
 *
 * Keeps caption history resilient across page refreshes, captures spoken replies
 * via Web SpeechRecognition when enabled, and formats TXT/VTT/SRT/JSON exports.
 */

import { LANGUAGES } from "./translate.js?v=24";

const SESSION_KEY = "signal.session.v1";

function pad(n, width = 2) {
  return String(n).padStart(width, "0");
}

function formatSubtitleTimestamp(ms, decimalSep) {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const millis = Math.floor(ms % 1000);
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}${decimalSep}${pad(millis, 3)}`;
}

function buildSubtitleCues(entries, startTime, decimalSep, header = []) {
  const lines = [...header];
  const t0 = startTime || (entries.length ? entries[0].timestampMs : Date.now());
  entries.forEach((entry, i) => {
    const startMs = Math.max(0, (entry.timestampMs || Date.now()) - t0);
    const endMs = startMs + 2000;
    const prefix = entry.speaker === "Caller" ? "[Caller] " : "";
    lines.push(String(i + 1));
    lines.push(
      `${formatSubtitleTimestamp(startMs, decimalSep)} --> ${formatSubtitleTimestamp(endMs, decimalSep)}`,
    );
    lines.push(`${prefix}${entry.word}`);
    lines.push("");
  });
  return lines.join("\n");
}

export function buildTranscriptDownload(format, text, entries, sessionStartTime) {
  const stamp = Date.now();
  if (format === "vtt") {
    return {
      mime: "text/vtt;charset=utf-8",
      filename: `signal-transcript-${stamp}.vtt`,
      content: buildSubtitleCues(entries, sessionStartTime, ".", [
        "WEBVTT - Signal Gesture Transcript",
        "",
      ]),
    };
  }
  if (format === "srt") {
    return {
      mime: "application/x-subrip;charset=utf-8",
      filename: `signal-transcript-${stamp}.srt`,
      content: buildSubtitleCues(entries, sessionStartTime, ","),
    };
  }
  if (format === "json") {
    return {
      mime: "application/json;charset=utf-8",
      filename: `signal-transcript-${stamp}.json`,
      content: JSON.stringify(
        {
          application: "Signal",
          exportedAt: new Date().toISOString(),
          transcript: text,
          totalWords: entries.length,
          entries,
        },
        null,
        2,
      ),
    };
  }

  const lines = [
    `Signal transcript — ${new Date().toLocaleString()}`,
    "",
    text,
    "",
    "Conversation & word log",
    ...entries.map((e) => `  ${e.time}  ${e.speaker === "Caller" ? "[Caller] " : ""}${e.word}`),
  ];
  return {
    mime: "text/plain;charset=utf-8",
    filename: `signal-transcript-${stamp}.txt`,
    content: lines.join("\n"),
  };
}

export class SessionStore {
  load() {
    try {
      const raw = localStorage.getItem(SESSION_KEY);
      if (!raw) return null;
      const data = JSON.parse(raw);
      if (!data || typeof data !== "object") return null;
      const transcript = typeof data.transcript === "string" ? data.transcript : "";
      const entries = Array.isArray(data.entries) ? data.entries.slice(-300) : [];
      const sessionStartTime = typeof data.sessionStartTime === "number" ? data.sessionStartTime : null;
      if (!transcript && !entries.length) return null;
      return { transcript, entries, sessionStartTime };
    } catch {
      return null;
    }
  }

  save({ transcript = "", entries = [], sessionStartTime = null }) {
    try {
      if (!transcript && !entries.length) {
        localStorage.removeItem(SESSION_KEY);
        return;
      }
      localStorage.setItem(
        SESSION_KEY,
        JSON.stringify({
          transcript,
          entries: entries.slice(-300),
          sessionStartTime,
        }),
      );
    } catch {
      /* Storage full or blocked */
    }
  }

  clear() {
    try {
      localStorage.removeItem(SESSION_KEY);
    } catch {}
  }
}

export class SpeechListener {
  constructor({ onPhrase, onError, onStateChange } = {}) {
    this.onPhrase = onPhrase;
    this.onError = onError;
    this.onStateChange = onStateChange;
    this.active = false;
    this.lang = "en";
    this.recognition = null;
  }

  static get supported() {
    return (
      typeof window !== "undefined" &&
      Boolean(window.SpeechRecognition || window.webkitSpeechRecognition)
    );
  }

  setLanguage(lang) {
    this.lang = lang || "en";
    if (this.recognition) {
      this.recognition.lang = LANGUAGES[this.lang]?.bcp47 || "en-US";
    }
  }

  start() {
    if (!SpeechListener.supported || this.active) return false;
    const Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
    const rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = false;
    rec.lang = LANGUAGES[this.lang]?.bcp47 || "en-US";

    rec.onresult = (event) => {
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const res = event.results[i];
        if (res.isFinal) {
          const spoken = res[0]?.transcript?.trim();
          if (spoken) this.onPhrase?.(spoken);
        }
      }
    };
    rec.onerror = (e) => {
      if (e.error === "not-allowed" || e.error === "service-not-allowed") {
        this.active = false;
        this.onStateChange?.(false);
        this.onError?.("Microphone permission denied.");
      }
    };
    rec.onend = () => {
      if (this.active) {
        try {
          rec.start();
        } catch {
          this.active = false;
          this.onStateChange?.(false);
        }
      } else {
        this.onStateChange?.(false);
      }
    };

    this.recognition = rec;
    this.active = true;
    try {
      rec.start();
      this.onStateChange?.(true);
      return true;
    } catch {
      this.active = false;
      this.onStateChange?.(false);
      return false;
    }
  }

  stop() {
    this.active = false;
    try {
      this.recognition?.stop();
    } catch {}
    this.recognition = null;
    this.onStateChange?.(false);
  }
}

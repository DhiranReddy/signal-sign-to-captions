/**
 * On-device multi-language phrase translation & voice localization.
 *
 * Uses an instant offline dictionary for Signal's curated phrases and common
 * words across English, Spanish, French, German, Hindi, and Japanese, and
 * progressively upgrades free-form fingerspelled sentences when Chrome's
 * local Translator API is present. No text leaves the browser.
 */

export const LANGUAGES = {
  en: { name: "English", bcp47: "en-US" },
  es: { name: "Español", bcp47: "es-ES" },
  fr: { name: "Français", bcp47: "fr-FR" },
  de: { name: "Deutsch", bcp47: "de-DE" },
  hi: { name: "हिन्दी", bcp47: "hi-IN" },
  ja: { name: "日本語", bcp47: "ja-JP" },
};

const DICTIONARY = {
  es: {
    hello: "Hola",
    goodbye: "Adiós",
    yes: "Sí",
    no: "No",
    please: "Por favor",
    "thank you": "Gracias",
    help: "Ayuda",
    "i love you": "Te quiero",
    ok: "De acuerdo",
    water: "Agua",
    food: "Comida",
    you: "Tú",
    stop: "Alto",
    more: "Más",
    "can you hear me?": "¿Me escuchas?",
    "please mute": "Silencia por favor",
    "one moment please": "Un momento por favor",
    "i have a question": "Tengo una pregunta",
  },
  fr: {
    hello: "Bonjour",
    goodbye: "Au revoir",
    yes: "Oui",
    no: "Non",
    please: "S'il vous plaît",
    "thank you": "Merci",
    help: "À l'aide",
    "i love you": "Je t'aime",
    ok: "D'accord",
    water: "Eau",
    food: "Nourriture",
    you: "Vous",
    stop: "Arrêtez",
    more: "Plus",
    "can you hear me?": "M'entendez-vous ?",
    "please mute": "Coupez votre micro",
    "one moment please": "Un instant s'il vous plaît",
    "i have a question": "J'ai une question",
  },
  de: {
    hello: "Hallo",
    goodbye: "Auf Wiedersehen",
    yes: "Ja",
    no: "Nein",
    please: "Bitte",
    "thank you": "Danke",
    help: "Hilfe",
    "i love you": "Ich liebe dich",
    ok: "In Ordnung",
    water: "Wasser",
    food: "Essen",
    you: "Du",
    stop: "Stopp",
    more: "Mehr",
    "can you hear me?": "Können Sie mich hören?",
    "please mute": "Bitte stummschalten",
    "one moment please": "Einen Moment bitte",
    "i have a question": "Ich habe eine Frage",
  },
  hi: {
    hello: "नमस्ते",
    goodbye: "अलविदा",
    yes: "हाँ",
    no: "नहीं",
    please: "कृपया",
    "thank you": "धन्यवाद",
    help: "मदद",
    "i love you": "मैं तुमसे प्यार करता हूँ",
    ok: "ठीक है",
    water: "पानी",
    food: "खाना",
    you: "आप",
    stop: "रुकिए",
    more: "और",
    "can you hear me?": "क्या आप मुझे सुन सकते हैं?",
    "please mute": "कृपया म्यूट करें",
    "one moment please": "एक क्षण कृपया",
    "i have a question": "मेरा एक सवाल है",
  },
  ja: {
    hello: "こんにちは",
    goodbye: "さようなら",
    yes: "はい",
    no: "いいえ",
    please: "お願いします",
    "thank you": "ありがとう",
    help: "助けて",
    "i love you": "愛しています",
    ok: "了解",
    water: "水",
    food: "食べ物",
    you: "あなた",
    stop: "止まって",
    more: "もっと",
    "can you hear me?": "聞こえますか？",
    "please mute": "ミュートしてください",
    "one moment please": "少々お待ちください",
    "i have a question": "質問があります",
  },
};

const translatorCache = new Map();

/** Instant offline translation for known signs and common call phrases. */
export function translatePhrase(text, lang = "en") {
  if (!text || lang === "en" || !LANGUAGES[lang]) return text;
  const trimmed = text.trim();
  if (!trimmed) return text;
  const map = DICTIONARY[lang];
  if (!map) return text;
  return map[trimmed.toLowerCase()] || text;
}

/**
 * Translate arbitrary text, checking the curated offline table first and using
 * Chrome's on-device Translator API when available for custom/fingerspelled text.
 */
export async function translateText(text, lang = "en") {
  if (!text || lang === "en" || !LANGUAGES[lang]) return text;
  const direct = translatePhrase(text, lang);
  if (direct !== text) return direct;

  if (typeof globalThis.Translator?.create !== "function") {
    return text;
  }

  try {
    let instance = translatorCache.get(lang);
    if (!instance) {
      instance = await globalThis.Translator.create({
        sourceLanguage: "en",
        targetLanguage: lang,
      });
      translatorCache.set(lang, instance);
    }
    const out = await instance.translate(text.trim());
    return out || text;
  } catch {
    return text;
  }
}

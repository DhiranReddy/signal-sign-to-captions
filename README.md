# Signal — Real-Time Sign-to-Caption Studio

[![CI](https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml/badge.svg)](https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-signal--captions.vercel.app-0e7a43?style=flat)](https://signal-captions.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Real-time client-side assistive communication for **Zoom**, **Google Meet**, **Microsoft Teams**, and **OBS**. Show ASL letters, numbers, phrases, or motion gestures to your webcam and your message appears live as captions, synthesized speech, and shareable overlays — **with 100% of inference running locally in your browser** (zero video leaves the device).

## Two ways to run it

| | Web app (`web/`) | Desktop / ML toolchain (`main.py`, `tools/`) |
|---|---|---|
| **Live URL / For** | **[signal-captions.vercel.app](https://signal-captions.vercel.app)** (zero install) | Capturing datasets, training neural models, parity & diagnostics |
| **Inference** | In-browser MediaPipe WASM + exported JSON MLPs | Python + MediaPipe + OpenCV + scikit-learn |
| **Models** | Static 73-feature MLP (`96.7%` A–Z) + Temporal Sequence NN (`99.9%`) | Exports pure JSON weights cleanly shared across Python & JS |
| **Camera privacy** | Runs strictly on-device (`BroadcastChannel` + WebGPU/WASM) | Local only |

The web app is the shippable product; the Python toolchain trains, audits, and exports the JSON neural weights while verifying bit-level parity with JavaScript.

### Web app features

- **Hybrid neural + geometric engine**: fuses a **96.7% held-out accuracy** 73-feature static MLP (`A–Z`), a **99.9%** 128-feature temporal **Sequence Neural Network** (single-hand motion `J`, `Z`, `HELLO` + two-hand `STOP`, `MORE`, `GOODBYE`), and parity-verified geometric rules
- **Teach Your Hand (in-browser personalization)**: record custom poses or motion clips right in the browser, export/import unified `gesture_landmarks.jsonl` and `gesture_sequences.jsonl` datasets, and offline-retrain with `train_sequence_model.py`
- **Hands-free studio commands & Coach Mode**: two-hand open-palm modifier commands (`Backspace`, `Space`, `Read Aloud`, `Clear`) plus live finger-by-finger coaching with streak & weakest-sign practice tracking
- **Resilient speech & translation**: deduplicated Web Speech queue with rate/pitch/voice controls and on-device multi-language phrase translation (`EN`, `ES`, `FR`, `DE`, `HI`, `JA`) alongside **Caller Mic** dialogue logging
- **Caption Presenter & Always-On-Top PiP**: pop-out lower-third / OBS-ready presenter window (`BroadcastChannel` ready-handshake + theme sync) and Document Picture-in-Picture floating captions, plus `.vtt` / `.srt` / `.txt` export
- **Live telemetry & Battery Saver**: rolling inference latency & FPS HUD with adaptive throttling (`Auto`, `Full speed`, `15 fps Eco`) and full offline PWA service worker caching

### Run the web app locally

```bash
python3 tools/devserver.py
```

Then open <http://localhost:4173>. Camera access needs `localhost` or HTTPS.

**If the page looks stale after an update, hard-reload once** — `Cmd+Shift+R`
(macOS) or `Ctrl+Shift+R` (Windows/Linux). A cache entry created before the dev
server started sending `no-store` is never revalidated, so the browser will keep
serving it until you bypass the cache once. After that it stays fresh: the dev
server sends `no-store` and asset URLs carry a `?v=` version.

### Deploy it

It is a static site — no server, no build step. `vercel.json` is included:

```bash
npx vercel deploy --prod
```

Netlify, Cloudflare Pages, or GitHub Pages work the same way; publish the `web/`
directory. Hosting cost is zero and it scales to any number of users, because
every visitor's browser does its own inference.

### Regenerate the web model after retraining

The browser loads JSON, not joblib. After training, re-export and re-verify:

```bash
python tools/export_web_assets.py            # joblib -> web/public/model/*.json
python tools/check_web_parity.py             # asserts JS == Python
```

`check_web_parity.py` runs 200 random hands through both pipelines and fails if
features, confidences, or labels diverge. Run it before any deploy.

## What You Can Sign

| Category | Coverage |
|----------|----------|
| **Letters** | Full alphabet **A–Z** (ASL fingerspelling) |
| **Numbers** | **0–9** |
| **Words & phrases** | 50+ essentials: Hello, Thank you, Help, Water, Emergency, I love you, and more |

Spell any word letter-by-letter, use quick word gestures, or combine both in one message.

## How It Works

1. **Custom recognizer** combines rules with the trained landmark model.
2. **Letters** you sign are buffered into a word (shown as `spelling: HEL_`).
3. **Auto-space** — pause briefly (~0.7s) and the word is committed with a space after it.
4. **Auto-correct** — buffered letters are spell-checked (`H E L P` → `help`).
5. **Captions** update live for your video call.

## Standout Features

- **Personal profile calibration**: collect profile-specific samples and train a personalized model.
- **Active-learning loop in live app**: save confirmed predictions or relabel mistakes as new training samples.
- **Benchmark report generation**: export confusion matrix and metrics, with automatic delta vs previous benchmark.

## Quick Start

```bash
git clone https://github.com/DhiranReddy/signal-sign-to-captions.git
cd signal-sign-to-captions
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Best for video calls — large caption window + minimal overlay
python main.py --conference --caption-only

# Run with a personal profile model/dataset
python main.py --profile myname --conference --caption-only
```

## Using With Zoom / Meet / Teams

1. **Start the app** with conference mode:
   ```bash
   python main.py --conference --caption-only
   ```

2. **Position the "Captions for Meet/Zoom" window** at the bottom of your screen (like built-in meeting captions).

3. **Join your call** and share your camera as usual. Others see your video; you read/sign into the app.

4. **Optional — screen share captions**: Share only the caption window so everyone sees your text:
   - Zoom: Share → Window → select **Captions for Meet/Zoom**
   - Meet: Present → A window → select the caption window

5. **Copy transcript** anytime with `V` to paste into chat.

### Recommended Setup

- Plain background, good lighting, hand fully in frame
- Use **SPELL mode** (`M` to cycle) when spelling names or uncommon words
- Use **WORDS mode** for fast phrases (Hello, Thank you, Help)
- Use **ALL mode** (default) for mixed conversation

## ML + Auto-Correct

The app uses **machine learning** to recognize gestures more accurately:

| Component | Role |
|-----------|------|
| `models/gesture_mlp.json` | 73-feature static neural network (`73 → 320 → 160 → 26`) |
| `models/sequence_mlp.json` | 128-feature temporal sequence network for dynamic & 2-hand signs |
| Rule-based classifier | ASL letters, numbers, and phrases (600-case parity verified) |

**Auto-spacing:** Pause briefly (~0.7s) after spelling letters — the app commits the word and adds a space.

**Auto-correct:** Fingerspelled buffers are corrected against an English dictionary (e.g. `T H A N K` → `thank`).

Retrain the custom model anytime:
```bash
python train_gesture_model.py
```

Profile-specific training:
```bash
python train_gesture_model.py --profile myname --quality-check --show-report
```

## Add Your Own Custom Gestures

Use this workflow for fully custom labels and model behavior.

1. Capture samples for each gesture label (collect at least 100-200 per label):

```bash
python capture_gesture_dataset.py --label NEED_HELP --target 220
python capture_gesture_dataset.py --label CALL_DOCTOR --target 220
python capture_gesture_dataset.py --label THANK_YOU --target 220

# Collect into a specific profile
python capture_gesture_dataset.py --profile myname --label NEED_HELP --target 220
```

2. Train from the captured dataset:

```bash
python train_gesture_model.py --min-samples-per-label 20 --show-report
```

Training now applies automatic balancing + augmentation on the training split:

- Minority labels are upsampled to `--balance-target-per-label` (default `220`, capped by the largest class).
- Synthetic samples are created by adding feature-space noise controlled by `--augment-noise-std` (default `0.08`).

Example with explicit tuning:

```bash
python train_gesture_model.py \
    --min-samples-per-label 20 \
    --balance-target-per-label 260 \
    --augment-noise-std 0.06 \
    --show-report
```

Run a quality check before training:

```bash
python check_gesture_dataset.py --min-samples-per-label 20
```

Integrate quality checks directly into training:

```bash
python train_gesture_model.py --quality-check
python train_gesture_model.py --quality-check --strict-quality
```

Guided profile calibration (multi-label session):

```bash
python calibrate_profile.py --profile myname --per-label 90
```

Generate a benchmark report and confusion matrix:

```bash
python generate_benchmark_report.py --profile myname
```

3. Run the app normally. Any dataset label not in the built-in vocabulary is still shown as readable text (for example, `CALL_DOCTOR` appears as `Call Doctor`).

### Dataset Format

Samples are stored in `data/gesture_landmarks.jsonl`, one JSON object per line:

```json
{"label":"NEED_HELP","handedness":"Right","landmarks":[[x,y,z], ... 21 points]}
```

### Capture Controls

- `C`: capture one sample when a hand is detected
- `A`: toggle auto-capture mode
- `Q`: quit capture window

### Live Active-Learning Controls

- `K`: save current predicted gesture as a confirmed training sample
- `R`: open relabel mode, type correct label, then press Enter to save correction

## Controls

| Key | Action |
|-----|--------|
| Hold gesture | Add letter or word to captions |
| `Space` | Insert a space |
| `Backspace` | Delete last character |
| `C` | Clear transcript |
| `V` | Copy transcript to clipboard |
| `M` | Cycle mode: ALL → WORDS → SPELL |
| `T` | Toggle caption-only window (for Meet/Zoom overlay) |
| `F` | Toggle conference mode (cleaner view) |
| `H` | Show/hide hand skeleton overlay |
| `G` | Show/hide gesture reference guide |
| `K` | Save current prediction as a training sample |
| `R` | Relabel current frame and save correction sample |
| `Q` | Quit |

## Recognition Modes

| Mode | Best for |
|------|----------|
| **ALL** | Everyday mixed use — words, letters, numbers |
| **WORDS** | Fast conversation with common phrases |
| **SPELL** | Fingerspelling names, places, any word |

## Full Alphabet (A–Z)

| Letter | Hand shape |
|--------|------------|
| A | Fist, thumb to side |
| B | Flat hand, fingers up, thumb tucked |
| C | Curved hand |
| D | Index up, others curled |
| E | Fingers curled, thumb tucked |
| F | Thumb–index touch, 3 fingers up |
| G | Index points sideways |
| H | Index + middle sideways together |
| I | Pinky up |
| J | Pinky up (move for J motion) |
| K | Index + middle up, thumb between |
| L | Thumb + index (L shape) |
| M | Thumb under 3 fingers |
| N | Thumb under 2 fingers |
| O | Fingertips touch (O shape) |
| P | Like K, pointing down |
| Q | Thumb + index pointing down |
| R | Index + middle crossed |
| S | Closed fist |
| T | Thumb between index and middle |
| U | Index + middle together up |
| V | Index + middle spread (peace) |
| W | Index + middle + ring up |
| X | Index hooked/bent |
| Y | Thumb + pinky (shaka) |
| Z | Index up (move for Z motion) |

## Numbers (0–9)

| Number | Hand shape |
|--------|------------|
| 0 | O-shape (fingertips touch) |
| 1 | Index finger |
| 2 | Peace sign (V) |
| 3 | Three fingers up |
| 4 | Four fingers, thumb tucked |
| 5 | Open palm |
| 6–9 | Standard ASL number shapes |

## Common Words

Hello, Hi, Goodbye, Thank you, Please, Sorry, Yes, No, Help, Water, Food, Bathroom, Emergency, I love you, I understand, I don't understand, One moment please, Can you hear me, and more. Press `G` in the app for the on-screen guide.

## Project Structure

```
Hand Gesture Project/
├── main.py
├── capture_gesture_dataset.py
├── calibrate_profile.py
├── check_gesture_dataset.py
├── generate_benchmark_report.py
├── requirements.txt
├── README.md
└── src/
    ├── asl_alphabet.py      # A–Z recognition
    ├── asl_numbers.py       # 0–9 recognition
    ├── common_phrases.py    # 50+ word/phrase gestures
    ├── finger_geometry.py   # Hand shape analysis
    ├── gesture_ensemble.py  # Rules + custom model voting
    ├── ml_gesture_model.py  # Custom neural network
    ├── word_processor.py    # Auto-space + autocorrect
    ├── hand_tracker.py
    ├── caption_renderer.py
    └── conference_ui.py     # Zoom/Meet-friendly UI
models/
    └── gesture_mlp.joblib   # Trained landmark classifier
data/
    └── gesture_landmarks.jsonl  # Custom training samples (created by capture script)
profiles/
    └── <profile>/
        ├── gesture_landmarks.jsonl
        ├── gesture_mlp.joblib
        └── reports/
```

## Requirements

- Python 3.9+
- Webcam
- macOS, Linux, or Windows

## Recognition

### Training a model

The original training set was lost, so there is a tool to rebuild one from a
public dataset rather than recording thousands of samples by hand:

```bash
python tools/fetch_dataset.py      # download images, extract landmarks (~5 min)
python train_gesture_model.py --min-samples-per-label 20 --show-report
python tools/diagnose_model.py     # is the result actually usable?
python generate_benchmark_report.py  # confusion matrix on the persisted split
python tools/export_web_assets.py  # publish it to the web app
python tools/check_web_parity.py   # JS inference still matches Python
```

`fetch_dataset.py` pulls an ASL alphabet image set from Hugging Face, runs
MediaPipe over every image, and writes `data/gesture_landmarks.jsonl` — the same
format `capture_gesture_dataset.py` produces. MediaPipe finds a hand in about
77% of the images, giving ~8,400 samples across A–Z (250–355 per letter).

The current model reaches **96.6% on its held-out split** (1,683 samples) and
**91.2% ± 1.5% under 5-fold cross-validation**. Quote the cross-validated number:
a single split flatters whichever model happens to suit it.

Training records the baselines it was measured against, and refuses to let a
weak model pass unnoticed:

| model | held-out accuracy |
|---|---:|
| **this MLP** | **96.6%** |
| SVC (rbf) | 94.8% |
| RandomForest | 93.8% |
| k-NN (k=1) | 92.3% |

Two defaults are deliberate and were measured, not guessed:

- **Feature-space augmentation is off.** Adding gaussian noise to already
  normalised features cost 3.2 points. Re-enable with `--augment-noise-std`.
- **Inputs are standardised and training runs to convergence.** The original
  configuration had no scaler and used `early_stopping` on a second split
  carved out of the training set; together those cost ~6 points.

### Models are JSON, not pickle

`joblib` serialises with pickle, which **executes arbitrary code on load** — a
real risk given this project encourages sharing profile and calibration files.
Models are stored as plain JSON (weights, standardiser, labels, metadata) and
loaded by a small numpy forward pass in `src/model_io.py`, which is also the
reference for the maths `web/src/classifier.js` implements.

Convert an old model with `python tools/migrate_model.py path/to/model.joblib`;
it prompts, because loading the pickle is itself the unsafe step.

### The evaluation split is persisted

The rows used for evaluation are stored in the model file alongside a
fingerprint of the dataset. `generate_benchmark_report.py` reuses exactly those
rows, and warns loudly if the dataset has changed since training — otherwise
appending samples silently reshuffles the split and scores the model on its own
training data.

> **Licensing:** the default dataset declares no license on its dataset card.
> That is fine for local experiments, but confirm terms before deploying a model
> trained on it publicly. Use `--dataset` to point at a source you have cleared.

### Word and phrase gestures

Phrases use shapes chosen to be guessable rather than inherited:

| Gesture | Means | Why |
|---|---|---|
| 👍 Thumb up | Yes | universal |
| 👎 Thumb down | No | the same hand, inverted |
| 🤟 Thumb + index + pinky | I love you | the ASL sign |
| 🤘 Index + pinky, thumb in | Help | horns; the thumb is what separates it from *I love you* |
| 👌 Thumb–index ring | OK | universal |
| 🖐 Open hand, spread | Hello | a wave |
| 🤚 Open hand, together | Please | held out flat |
| 👉 Index sideways | You | pointing at the person |
| Flat hand sideways | Thank you | the ASL sign, leaving the chin |
| Three fingers + thumb | Water | a W, with the thumb out so it isn't the letter |
| Gathered fingertips | Food | lifting food to your mouth |

Only **thumb up, thumb down and I-love-you** use shapes no letter or digit
wants, so those read in any mode. The rest overlap a letter — horns also
satisfies the loose rule for `C`, an open palm is also `5` — and win because
phrases are matched first. Switch to **Letters** mode when fingerspelling.

Each one has a diagram and a one-line rationale in the in-app guide.

### Recording your own data

The browser's *Teach your hand* panel is also a data collector. **Export
dataset** writes `gesture_landmarks.jsonl` in the same format, so samples
recorded in the browser can be merged into a training run:

```bash
cat ~/Downloads/gesture_landmarks.jsonl >> data/gesture_landmarks.jsonl
python train_gesture_model.py --min-samples-per-label 20 --show-report
```

**Import** loads such a file back into the browser, so a calibration set can be
shared between machines.

### A note on validating models

The model that originally shipped was degenerate. Probed across 3000 hand poses:

| measure | value |
|---|---|
| inputs answered `HELP` | **61%** |
| labels never predicted | **20 of 47** (incl. A D E M O R S T U W X 0 2 6 9) |
| mean top probability | 0.570 (gate is 0.56) |

It answers `HELP` at 0.94 confidence for a plain V sign. Its training set is
missing and its architecture does not match `_build_classifier()`, so it can be
neither retrained nor evaluated. Reproduce with `tools/diagnose_model.py`.

That model has been replaced by one trained on the fetched dataset. The episode
is why `tools/diagnose_model.py` exists: a collapsed classifier passes every
smoke test while being useless in the app.

Note that synthetic probes can only detect collapse, not confirm quality — they
are perturbed open palms, not a real hand distribution. The held-out accuracy in
the model's metadata is the number to trust.

### How a reading is decided

1. **Your calibration samples**, when you have recorded any (highest priority)
2. **The trained model**, for A–Z, when at least 70% confident
3. **Geometric rules** — `web/src/rules.js`, a port of `asl_alphabet.py`,
   `asl_numbers.py` and the phrase rules, verified against the Python originals
   by `tools/check_rules_parity.py` (0 mismatches over 600 hands)

Digits and phrases are outside the model's vocabulary, so the rules own those
outright. Which source is better on any given webcam is genuinely unknown — the
model's accuracy is measured on posed photographs, not live video — so it stays
switchable rather than assumed correct.

### Personal calibration

1. Pick a gesture under *Teach your hand*.
2. Hold the shape and press **Record** — 15 samples, moving your hand slightly.
3. From 5 samples up, your own examples are matched first. The live readout
   shows `· yours` when a reading came from them.

Samples are 73-d feature vectors in `localStorage` — the same features the model
uses, so the two are directly comparable. Nothing is uploaded.

The gesture guide flags the shapes a still-image recogniser genuinely cannot
separate (`O`/`0`, `V`/`2`, `F`/`9`, a held `J`/`I`) and notes that the shipped
rules pinch the wrong finger for `7` and `8`. Switching to Letters or Words mode
removes the cross-category collisions.

## Tests & Verification

Run the entire web, Python, parity, and model-health gate in one command:

```bash
python tools/verify_all.py
```

Or run individual checks directly:

```bash
python -m pytest tests/ -q          # 65 Python tests (features, datasets, parity, sequence)
node --test "web/test/*.test.mjs"   # 86 Node tests (calibration, speech, telemetry, rules, words)
python tools/check_web_parity.py    # 200 static + 40 sequence parity assertions
python tools/check_rules_parity.py  # 600 JS == Python rule parity assertions
python tools/diagnose_model.py      # Collapse guard + per-class F1 & confusion diagnostics
```

Covers feature-extraction invariants (translation/scale/handedness), the
fingerspelling buffer and autocorrect, dataset validation, and profile path
sanitization.

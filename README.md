# Signal — Real-Time Sign-to-Caption Studio

[![CI](https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml/badge.svg)](https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-signal--captions.vercel.app-0e7a43?style=flat)](https://signal-captions.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Real-time client-side assistive communication for **Zoom**, **Google Meet**, **Microsoft Teams**, and **OBS**. Show ASL fingerspelling, ASL numbers, a few custom gesture shortcuts, or motion gestures to your webcam and your message appears live as captions, synthesized speech, and shareable overlays — **with 100% of inference running locally in your browser** (zero video leaves the device).

**No camera?** Press **Watch a demo** on the landing card. It plays real hand
poses (held-out photos the model never trained on, picked by
`tools/make_demo.py`) through the same pipeline a webcam frame takes:
recognizer, hold-to-commit, autocorrect, captions and speech. `web/test/demo.test.mjs`
replays it with the shipped model and fails if it doesn't spell "HELLO WORLD"
exactly, without autocorrect.

## Two ways to run it

| | Web app (`web/`) | Desktop / ML toolchain (`main.py`, `tools/`) |
|---|---|---|
| **Live URL / For** | **[signal-captions.vercel.app](https://signal-captions.vercel.app)** (zero install) | Capturing datasets, training neural models, parity & diagnostics |
| **Inference** | In-browser MediaPipe WASM + exported JSON MLPs | Python + MediaPipe + OpenCV + scikit-learn |
| **Models** | Static 52-feature MLP, 3-seed ensemble (A–Z + NO_SIGN, `90.9%` 5-fold CV) + Temporal Sequence NN | Exports pure JSON weights cleanly shared across Python & JS |
| **Camera privacy** | Runs strictly on-device (`BroadcastChannel` + WebGPU/WASM) | Local only |

The web app is the shippable product; the Python toolchain trains, audits, and exports the JSON neural weights while verifying bit-level parity with JavaScript.

### Web app features

- **Hybrid neural + geometric engine**: fuses a 52-feature static MLP ensemble (`A–Z`, **90.9%** under session-held-out cross-validation, with a trained `NO_SIGN` class so between-sign poses stay silent), a 128-feature temporal **Sequence Neural Network** (single-hand motion `J`, `Z`, `HELLO` + two-hand `STOP`, `MORE`, `GOODBYE`), and parity-verified geometric rules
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
| **Numbers** | **0–9**, standard ASL handshapes (use **Numbers** mode for 0, 2, 4, 6, 9) |
| **Gesture shortcuts** | Hello, Yes, No, Help, Water, I love you and more — mostly custom shapes, **not ASL signs** |

### What is measured and what isn't

| Category | How it's recognised | Evidence |
|---|---|---|
| Letters A–Z | Neural net (3-seed ensemble) + rules for motion letters | Held-out photos: most letters ≥ 89%; weakest are P 49%, Q 62%, J 71%, Z 81%, K 82% |
| Digits 0–9 | Geometric rules | Synthetic hand poses only — no real digit photos yet |
| Gesture shortcuts | Geometric rules | Not measured on real photos |
| Motion (J, Z, waves) | Sequence network | Trained and tested on synthetic trajectories only |

ASL reuses handshapes: 0 is O, 2 is V, 4 is B, 6 is W and 9 is F. A single frame
can't tell them apart, so **Letters** mode reads them as letters and **Numbers**
mode reads them as digits. Of the gesture shortcuts, only *I love you* and the
*Thank you* handshape come from ASL; the rest are invented to be easy to remember.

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
- Use **WORDS mode** for the gesture shortcuts (Hello, Yes, Help)
- Use **NUMBERS mode** for digits — 0, 2, 4, 6 and 9 share handshapes with O, V, B, W and F
- Use **ALL mode** (default) for mixed conversation

## ML + Auto-Correct

The app uses **machine learning** to recognize gestures more accurately:

| Component | Role |
|-----------|------|
| `models/gesture_mlp.json` | 52-feature static neural network (`52 → 320 → 160 → 27`, A–Z + `NO_SIGN`) |
| `models/sequence_mlp.json` | 128-feature temporal sequence network for dynamic & 2-hand signs |
| Rule-based classifier | ASL digits, motion letters and gesture shortcuts (JS ↔ Python parity: 600 cases) |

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

Training builds extra rows from the training split only:

- `--augment-copies` (default `3`): geometric variants of each hand — rotation
  about the wrist (±20°), horizontal stretch, and joint jitter scaled to palm size.
- `--reject-ratio` (default `0.25`): synthetic `NO_SIGN` hands, blended 30–70%
  between two different signs, so the model learns to stay silent mid-transition.
- `--backend torch`: train a BatchNorm + dropout MLP in PyTorch instead
  (`pip install torch`). BatchNorm is folded into the weights on export, so it
  produces the same JSON and runs unchanged in the browser.

```bash
python train_gesture_model.py --augment-copies 4 --reject-ratio 0.3 --show-report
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
| **WORDS** | Gesture shortcuts only |
| **SPELL** | Fingerspelling names, places, any word |
| **NUMBERS** | Digits 0–9 only, so 0/2/4/6/9 aren't read as O/V/B/W/F |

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
    ├── common_phrases.py    # Gesture shortcuts (custom, not ASL)
    ├── finger_geometry.py   # Hand shape analysis
    ├── gesture_ensemble.py  # Model-first fusion + voting (same order as the web)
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

#### How it is evaluated

The rows were captured in sessions (a photo shoot, a recording run), so
neighbouring rows are near-duplicates. A random train/test split puts those
twins on both sides and scored the old model **96.7%**. Evaluation now holds
out **the last 20% of every label as one block**, and cross-validation uses
contiguous folds, which is what a new session or a new camera actually sees.

| | value |
|---|---:|
| **5-fold contiguous CV** (quote this one) | **90.9% ± 2.4%** |
| held-out block (1,682 samples) | 93.9% |
| live output after the confidence gate: correct / wrong / held back | 92.6% / 3.4% / 4.0% |
| between-sign poses captioned as a letter | **21.1%** (was ~92%) |

Baselines trained on the same rows, scored on the same block:

| model | held-out accuracy |
|---|---:|
| **this MLP ensemble** | **93.9%** |
| SVC (rbf) | 93.7% |
| one MLP (before the ensemble) | 93.0% |
| k-NN (k=1) | 90.4% |
| RandomForest | 90.0% |

A single MLP lost to the SVC here; the browser runs dense networks only, so
the fix was a better network rather than a different model family.

**Seed ensemble.** Three MLPs trained from different seeds (each with its own
augmentation draw) and averaged. Under 5-fold contiguous CV it beat one
network in every fold (+0.4 to +1.4 points; 89.8% → 90.9%; Q F1 0.69 → 0.73),
and confident (≥ 0.7) wrong predictions fell from 7.3% to 4.8% of photos.
Five seeds added only 0.3 more for 5/3 the download. Train with
`--ensemble-size 1` for a single network.

Measured, not guessed (5-fold contiguous CV, same MLP):

| change | clean | camera resolution doubled | hand rotated ±20° |
|---|---:|---:|---:|
| old 73 features (x, y, z) | 90.9% | 87.9% | 90.5% |
| 52 features (z dropped) | 91.3% | 91.3% | 90.8% |
| 52 + landmark augmentation | **92.3%** | **92.3%** | **92.1%** |
| ↳ + `NO_SIGN` class | 89.8% | — | — |
| ↳ × 3-seed ensemble (shipped) | 90.9% | — | — |

- **z is dropped.** Capture stores x/y in pixels but z in MediaPipe's
  normalized units, so z/palm changes with camera resolution and the
  standardiser amplified it into noise. Re-extracting the dataset with z in
  pixel units did not help either (89.3% vs 89.5%, more wrong captions):
  monocular depth carries little signal for these hand shapes.
- **Q is the weak letter, and data is the fix.** It has the fewest samples
  (250 vs ~330) and is G pointed down; cross-validated F1 sits at ~0.70 under
  every variant tried (rotation range, blend range, class balancing, PyTorch,
  explicit finger-joint angles: +15 bend cosines 88.9%, +30 signed angles
  90.0% vs 89.8%, inside the fold noise and worse on P). The seed ensemble lifts it
  just over the floor (see below), but more Q photos remain the real fix.
- **The G/Q errors are mostly not label noise.** Rows where cross-validated
  predictions confidently disagree with the label (3.2%, mostly G↔Q, J↔I, P↔K,
  Z↔X) were traced back to their source images (`fetch_dataset.py` now records
  `source_index`). Nearly all are correctly labelled: the dataset is video
  frames with rotated copies, and a G turned 90° *is* a Q. Dropping them would
  only flatter the score.
- **Training on the browser's landmark extractor does not help.** The dataset
  was extracted with MediaPipe's legacy Hands API, the browser runs Tasks. On
  the same held-out images the shipped model scores 94.6% on legacy landmarks
  and 92.7% on Tasks landmarks, but a model retrained on Tasks landmarks of the
  same training images scores 92.2%: Tasks is simply harder on these images,
  and the landmark augmentation already covers the shift.
  `tools/diagnose_model.py` judges letters on cross-validated F1 and flags it
  (a CI warning annotation; only a collapsed or sub-70% model fails the run)
  until more Q samples are recorded.
- **Augment landmarks, not features.** Gaussian noise added to finished
  features cost 3.2 points; rotating and jittering the hand itself gains 1.
- **`NO_SIGN` trades ~2 points of raw accuracy for silence.** Without it, the
  gate let ~92% of in-between hand poses through as letters. The
  transition poses are synthetic blends, so the live rate will differ.
- **PyTorch vs sklearn is a tie here** (90.3% vs 89.8% CV, 92.2% vs 93.0%
  held out). With 8k rows and 52 features, the data limits accuracy more than
  the architecture.
- **The sequence model's 99.9% is on synthetic trajectories** from its own
  generator. `real_clip_accuracy` in its metadata becomes the real number once
  clips recorded in *Teach Your Hand* are passed with `--sequences`; they are
  split before being oversampled so copies cannot leak into the test set.

### How the browser combines model and rules

`web/src/recognizer.js` asks, in order: your own calibration samples (gated, below), then the
model when it is confident (≥ 0.6), then the geometric rules for what the model
cannot say (phrases and digits). Rule letters are used only with the model off.
`python tools/eval_pipeline.py` runs the real recognizer in Node over the
held-out photos and synthetic between-sign poses:

| ALL mode | correct | wrong | between-sign captioned |
|---|---:|---:|---:|
| old order (rule phrases first, rule-letter fallback) | 62.2% | 37.6% | 91.9% |
| current order, one network (threshold 0.7) | 90.7% | 5.4% | 42.1% |
| **current order, 3-seed ensemble (threshold 0.6)** | **92.2%** | **4.5%** | **41.1%** |

Static phrase rules fired on a third of all letter photos (FOOD on E/M/O, YES
on A, OK on F, PLEASE on C) and used to outrank a model that had read the
letter correctly; rule letters alone are 27% accurate. A phrase whose
handshape *is* a letter is still reachable in **Words** mode. A real open palm
is `NO_SIGN` to the model, so HELLO still works in ALL mode.

Averaging seeds lowers the top probability, so the ensemble uses a lower
threshold. It beats the single network at 0.6, 0.65 and 0.7 alike; 0.6 is
the point that is better on all three columns at once.

**Teach Your Hand is gated by the model.** Personal samples used to win
whenever a pose was merely near one (k-NN distance < 1.45). Simulated by
teaching the first 10 held-out photos of a letter and signing the rest of
that session (`eval_pipeline.py` row `all, 10 taught/letter`), that let
teaching **S** caption 141 other letters as S, and teaching all 26 letters
*lowered* accuracy from 92.1% to 84.3% (13.3% wrong). A taught sample now
wins when it is a near-copy (distance < 0.5, 99%+ precise) or when the model
is not confident about a different label or about "between signs":

| all 26 letters taught | correct | wrong | between-sign captioned |
|---|---:|---:|---:|
| nothing taught | 92.2% | 4.5% | 41.1% |
| taught, old rule | 84.3% | 13.3% | 50.6% |
| **taught, gated** | **93.2%** | **4.3%** | **42.7%** |

**Whole words.** `python tools/eval_spelling.py` replays 150 words at 30 fps
through the shipped recognizer, hold-to-commit and autocorrect (each letter a
held-out photo with tracking jitter, 200 ms blends between letters). It found
that the auto-space pause kept counting while the next letter was being held,
so a between-sign frame early in a word could split it later on. Resetting the
pause whenever a sign is in view:

| letters mode, 330 ms hold, 600 ms per letter | character error | words exactly right |
|---|---:|---:|
| before (autocorrect on) | 12.9% | 74.7% |
| **after (autocorrect on)** | **6.5%** | **80.7%** |

A 250 ms hold scores slightly better in the simulator (5.9%, 82.7%), but blended
transitions are kinder than real hand movement, so the default stays 330 ms.

The displayed confidence is honest: on the held-out photos the ensemble's
expected calibration error is 2.1% (said 99% → right 97.5%), so no
temperature scaling is applied.

The desktop app (`src/gesture_ensemble.py`) follows the same order and is
measured on the same cases; it scores identically. Its old order (rule phrases
at 0.90 over the model) captioned 9.0% of photos wrong and 92.1% of
between-sign poses.

### One handedness convention

The training set was labelled with MediaPipe's legacy Hands API. The Tasks
API, which the browser and (since MediaPipe 0.10.30 dropped the legacy API)
the desktop app use, reports the **opposite** hand: 0 of 61 test photos
agreed, identically in JS and Python. Because left hands are mirrored before
classification, the raw label mirrors every hand. In the browser the model
scored 11/61 on those photos; with the label converted at the detector
boundary (`fromTasksHandedness` in `web/src/features.js`, `to_pixel_hands` in
`src/hand_tracker.py`) it scores 58/61. Calibration samples saved before the
fix are flipped once on load.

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

### Gesture shortcuts (not standard ASL)

These are shortcuts, not ASL vocabulary — real ASL words mostly need motion
and location, which a single-frame classifier can't see. Shapes were chosen to
be guessable:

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
2. **The trained model**, for A–Z, when at least 60% confident
3. **Geometric rules** — `web/src/rules.js`, a port of `asl_alphabet.py`,
   `asl_numbers.py` and the phrase rules, verified against the Python originals
   by `tools/check_rules_parity.py` (0 mismatches over 600 hands)

Digits and gesture shortcuts are outside the model's vocabulary, so the rules own those
outright. Which source is better on any given webcam is genuinely unknown — the
model's accuracy is measured on posed photographs, not live video — so it stays
switchable rather than assumed correct.

### Personal calibration

1. Pick a gesture under *Teach your hand*.
2. Hold the shape and press **Record** — 15 samples, moving your hand slightly.
3. From 5 samples up, your own examples are matched first. The live readout
   shows `· yours` when a reading came from them.

Samples are raw landmarks in `localStorage`, turned into the same 52-d features
the model uses, so the two are directly comparable. Nothing is uploaded.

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

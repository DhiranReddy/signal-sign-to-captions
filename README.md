# Signal — real-time ASL fingerspelling to captions

[![CI](https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml/badge.svg)](https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/Live%20demo-signal--captions.vercel.app-0e7a43?style=flat)](https://signal-captions.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Sign to your webcam and Signal turns ASL fingerspelling into live captions and
speech for Zoom, Meet, Teams or OBS. Hand tracking and every neural network run
**in your browser**: no video leaves the device, and there's no server to pay for.

**[Try it → signal-captions.vercel.app](https://signal-captions.vercel.app)**
No camera? Press **Watch a demo** to see the real recognizer spell a phrase from recorded hand poses.

![Signal spelling HELLO WORLD in demo mode](docs/demo.gif)

## What it does

- **Fingerspelling A–Z** with a neural network, typed letter by letter into
  words, auto-spaced when you pause and autocorrected (`T H A N K` → `thank`).
- **Digits 0–9** in Numbers mode, plus **motion signs** (J, Z, waves, two-hand
  signs) from a sequence network that watches the hand move.
- **Captions for calls**: a pop-out presenter window for OBS, an always-on-top
  floating caption, speech out loud, and `.srt` / `.vtt` / `.txt` export.
- **Teach Your Hand**: record your own versions of a sign in the browser and the
  recognizer adapts to your hand, with nothing uploaded.
- **Coach mode**: practice signs with finger-by-finger feedback.
- **Hands-free commands** (space, undo, speak, clear) with a second hand, gesture
  shortcuts spoken in 5 other languages, and a mic transcript of the other speaker.
- **Works offline** as an installable PWA.

## Results

Measured on held-out photos the model never trained on, by scripts in `tools/`:

| | |
|---|---:|
| A–Z accuracy, 5-fold cross-validation on unseen recording sessions | **90.9% ± 2.4%** |
| Full recognizer, single frame: correct / wrong | **92.2% / 4.4%** |
| Whole words, 30 fps fingerspelling simulation: words exactly right | **80.7%** |
| Confidence calibration error (says 99% → right 97.5%) | **2.1%** |
| JavaScript vs Python, 200 model + 600 rule checks on random hands | **0 mismatches** |

A 3-seed MLP ensemble beat an RBF SVM, random forest and k-NN on the same split
(93.9% vs 93.7%, 90.0%, 90.4%). The whole-word simulator found a bug that split
slowly-spelled words in two; fixing it halved the character error rate
(12.9% → 6.5%).

## How it works

```mermaid
flowchart LR
  cam[Webcam] --> mp[MediaPipe hand landmarker<br/>WASM / GPU]
  mp --> feat[52 hand-shape features<br/>position + scale invariant]
  feat --> you{Your taught<br/>samples}
  you -- confident match --> hold
  you -- otherwise --> mlp{MLP ensemble<br/>≥ 60% sure}
  mlp -- letter --> hold
  mlp -- not a letter it knows --> rules[Geometric rules<br/>digits, shortcuts]
  rules --> hold
  mp --> seq[Sequence network<br/>J, Z, waves, 2 hands] --> hold
  hold[Hold to commit] --> words[Word buffer<br/>auto-space + autocorrect]
  words --> out[Captions · speech · PiP · presenter · export]
```

The model is trained in Python (scikit-learn or PyTorch), exported as plain
JSON weights and run by a small forward pass in JavaScript, which is checked
against Python on every CI run. A trained `NO_SIGN` class keeps the hand quiet
between letters, and your taught samples only override the model when they're
a near-exact match or the model isn't sure.

The full story, including what didn't work, is in **[Engineering notes](docs/ENGINEERING.md)**:
why the old 96.7% score was inflated by near-duplicate photos, why depth (z) was
dropped, how a mislabelled handedness convention cost 47 of 61 test photos, and
how Teach Your Hand used to make accuracy worse.

## Limits, honestly

- **Accuracy comes from photos, not live signers.** The model hasn't been
  tested with Deaf signers on real webcams; expect lower numbers there.
- **P and Q are weak** (49% and 62%); they're K and G pointed down.
- **Digits and gesture shortcuts use geometric rules** and have only been
  checked on synthetic hand poses. Most shortcuts (Hello, Help, Water…) are
  custom shapes, **not ASL signs**; only *I love you* and *Thank you* come from ASL.
- **Motion signs** are trained on synthetic movements only.
- **It's fingerspelling, not ASL translation.** ASL grammar, facial expression
  and most vocabulary are out of scope. It's no replacement for an interpreter.
- The training photos come from a public dataset with no stated license;
  check its terms before reusing the trained model.

## Tech

**Browser:** vanilla JavaScript ES modules, no framework or build step · MediaPipe
Tasks Vision (WASM + WebGL) · Web Speech API · Document Picture-in-Picture ·
BroadcastChannel · service worker (offline PWA) · hosted on Vercel.

**ML toolchain:** Python · MediaPipe · NumPy · scikit-learn · PyTorch (optional) ·
OpenCV desktop app.

**Quality:** GitHub Actions CI · 101 Node tests + 75 pytest tests · JS/Python
parity checks · model-collapse guard · end-to-end recognizer and spelling evaluations.

## Run it locally

The web app is a static site:

```bash
git clone https://github.com/DhiranReddy/signal-sign-to-captions.git
cd signal-sign-to-captions
python3 tools/devserver.py        # → http://localhost:4173
```

Camera access needs `localhost` or HTTPS. To deploy, publish the `web/`
folder to any static host (`npx vercel deploy --prod` works as-is).

To retrain models, run the checks or use the desktop app with its caption
window for calls, see **[Desktop app and training](docs/DESKTOP.md)**.

```bash
pip install -r requirements.txt -r requirements-dev.txt
python tools/verify_all.py        # every test, parity check and evaluation
```

## Project layout

```
web/                    the app: a static site, no build step
  src/recognizer.js       decides each frame: your samples → model → rules
  src/classifier.js       MLP ensemble forward pass (JSON weights)
  src/sequence.js         motion and two-hand sequence network
  src/rules.js            geometric rules for digits and shortcuts
  src/commit.js           hold-to-commit timing
  src/words.js            word buffer, auto-space, autocorrect
  src/demo.js             the camera-free demo
  public/model/           exported model weights
  test/                   Node tests
src/                    Python: features, rules, model I/O, training, desktop app
tools/                  dataset fetch, export, parity checks, evaluations, simulators
tests/                  pytest suite
models/                 trained models (JSON)
docs/                   engineering notes, desktop guide
```

## License

[MIT](LICENSE) © 2026 Dhiran Reddy

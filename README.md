<p align="center">
  <img src="docs/media/signal-mark.svg" width="72" alt="Signal logo">
</p>

<h1 align="center">Signal</h1>

<p align="center">
  <b>Sign to your webcam and Signal turns ASL fingerspelling into live captions and speech, with every neural network running in your browser.</b>
</p>

<p align="center">
  <a href="https://signal.dhiranreddy.cyou"><b>Live app</b></a> ·
  <a href="docs/demo.gif"><b>Demo</b></a> ·
  <a href="docs/ENGINEERING.md">Engineering notes</a> ·
  <a href="docs/DESKTOP.md">Desktop app and training</a> ·
  <a href="#run-it-locally">Run it locally</a>
</p>

<p align="center">
  <a href="https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DhiranReddy/signal-sign-to-captions/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-ES_modules-F7DF1E?logo=javascript&logoColor=black">
  <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-hand_tracking-0097A7?logo=google&logoColor=white">
  <img alt="Python" src="https://img.shields.io/badge/Python-training-3776AB?logo=python&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-176-0a5c36">
  <img alt="PWA" src="https://img.shields.io/badge/PWA-works_offline-5A0FC8?logo=pwa&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>

<p align="center">
  <a href="https://signal.dhiranreddy.cyou"><img src="docs/demo.gif" width="900" alt="Signal spelling HELLO WORLD in demo mode"></a>
  <br><sub>No camera? Press <b>Watch a demo</b> on the live app to see the real recognizer spell a phrase from recorded hand poses.</sub>
</p>

---

## What Signal is

Signal turns ASL fingerspelling into captions and speech for Zoom, Meet, Teams or OBS. Hand tracking and every neural network run **in the browser**: no video leaves the device, and there's no server to pay for.

It reads letters A to Z with a neural network, types them into words with auto-spacing and autocorrect (`T H A N K` → `thank`), handles digits in Numbers mode, and recognises motion signs like J, Z and waves with a second network that watches the hand move.

> Designed, built, trained and tested by **Dhiran Reddy**.

---

## Product tour

### Captions for your calls

<img src="docs/media/teach.png" width="900" alt="Signal after the demo has spelled Hello world, with the caption panel and the Teach tab open">

Signed words land in the live caption bar. From there they can be read aloud, floated in an always-on-top window, sent to a pop-out presenter window for OBS, or exported as `.srt`, `.vtt` or `.txt`.

### Teach it your hand

The **Teach** tab records your own versions of any letter, digit or phrase. With two or more signs recorded, Signal trains a small network in the browser tailored to your hand, and nothing is uploaded. You can also bind a hand shape to a custom sentence, such as "Can you hear me?".

### Practise with a coach

<img src="docs/media/coach.png" width="900" alt="The Coach tab showing the target sign A with a hand diagram">

**Coach** mode shows a target sign with a diagram and gives finger-by-finger feedback while you practise, without adding the practice to your transcript.

### More

- **Hands-free commands** (space, undo, speak, clear) with a second hand.
- **Gesture shortcuts** spoken in 5 other languages, and a mic transcript of the other speaker.
- **Works offline** as an installable PWA.

---

## By the numbers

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

## Tech stack

| Layer | Technology |
| --- | --- |
| **Browser** | Vanilla JavaScript ES modules, no framework or build step |
| **Vision** | MediaPipe Tasks Vision (WASM + WebGL) hand landmarker |
| **Models** | 3-seed MLP ensemble for letters, sequence network for motion and two-hand signs, exported as JSON weights |
| **Speech and calls** | Web Speech API, Document Picture-in-Picture, BroadcastChannel |
| **Offline** | Service worker, installable PWA, hosted on Vercel |
| **Training** | Python, MediaPipe, NumPy, scikit-learn, PyTorch (optional), OpenCV desktop app |
| **Quality** | GitHub Actions CI, 101 Node tests and 75 pytest tests, JavaScript and Python parity checks |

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

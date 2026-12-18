# Desktop app and training toolchain

The Python side of Signal: an OpenCV desktop app with a caption window for
video calls, and the pipeline that builds, measures and exports the models the
web app runs. Needs Python 3.12 (what CI uses), a webcam, and macOS, Linux or
Windows.

## Publish a retrained model to the web app

The browser loads JSON, not joblib. After training, re-export and re-verify:

```bash
python tools/export_web_assets.py            # joblib -> web/public/model/*.json
python tools/check_web_parity.py             # asserts JS == Python
```

`check_web_parity.py` runs 200 random hands through both pipelines and fails if
features, confidences, or labels diverge. Run it before any deploy.

## Quick start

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

## Using it with Zoom / Meet / Teams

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

### Recommended setup

- Plain background, good lighting, hand fully in frame
- Use **SPELL mode** (`M` to cycle) when spelling names or uncommon words
- Use **WORDS mode** for the gesture shortcuts (Hello, Yes, Help)
- Use **NUMBERS mode** for digits — 0, 2, 4, 6 and 9 share handshapes with O, V, B, W and F
- Use **ALL mode** (default) for mixed conversation

## Models and autocorrect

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

## Add your own gestures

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
| `M` | Cycle mode: ALL → WORDS → SPELL → NUMBERS |
| `T` | Toggle caption-only window (for Meet/Zoom overlay) |
| `F` | Toggle conference mode (cleaner view) |
| `H` | Show/hide hand skeleton overlay |
| `G` | Show/hide gesture reference guide |
| `K` | Save current prediction as a training sample |
| `R` | Relabel current frame and save correction sample |
| `Q` | Quit |

## Recognition modes

| Mode | Best for |
|------|----------|
| **ALL** | Everyday mixed use — words, letters, numbers |
| **WORDS** | Gesture shortcuts only |
| **SPELL** | Fingerspelling names, places, any word |
| **NUMBERS** | Digits 0–9 only, so 0/2/4/6/9 aren't read as O/V/B/W/F |

## Alphabet (A–Z)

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
| 2 | Index + middle spread, thumb in (V) |
| 3 | Thumb, index, middle |
| 4 | Four fingers, thumb tucked |
| 5 | Open palm |
| 6 | Thumb touches pinky; index, middle, ring up |
| 7 | Thumb touches ring; index, middle, pinky up |
| 8 | Thumb touches middle; index, ring, pinky up |
| 9 | Thumb touches index; middle, ring, pinky up |

0, 2, 4, 6 and 9 share handshapes with O, V, B, W and F: use NUMBERS mode for digits.

## Gesture shortcuts

Hello, Yes, No, Help, Water, Food, Please, OK, I love you and more. Most are
custom shapes, **not ASL signs** — see
[Engineering notes](ENGINEERING.md#gesture-shortcuts-not-standard-asl). Press `G` in
the app for the on-screen guide.

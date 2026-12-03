# ISL Sign Recognition

Real-time Indian Sign Language (ISL) hand-sign recognition: webcam in, words
on screen. Train it from your own webcam, from uploaded images or videos, or
live while the app is running — all three paths feed the same model.

## What makes this ISL-specific, not a re-skinned ASL demo

ISL fingerspelling is **two-handed** (BSL-derived), unlike ASL's one-handed
alphabet. That one fact breaks most sign-language tutorial code you'll find
online, which assumes a single hand. This project is built around it from
the ground up:

- every feature vector reserves two hand slots and encodes the geometry
  *between* the hands (distance, relative scale, relative position), not
  just each hand in isolation;
- the label set follows the documented structure of the ISL manual alphabet:
  vowels A/E/I/O/U are the dominant index finger touching each digit of the
  passive hand in turn; letters like C/D/J/K/P/Q/T/V/X/Y trace their own
  shape; J and Z involve movement and are trained on the dynamic head;
- enrollment shows the relevant hint for each letter as you record it.

## Features

- **Real-time recognition** — webcam in, recognised letters/words on screen.
- **Two-handed aware** throughout the pipeline, not bolted on afterward.
- **Three ways to train**, all producing the same kind of model:
  - guided webcam enrollment (`isl enroll`) with a countdown, per-sign
    hints, redo/skip;
  - bulk import from uploaded images, videos, or a zip (`isl ingest`);
  - **live retraining inside the running app** (press `T`) — type a sign
    name, hold `R` to record, press Enter, and it's usable immediately, no
    restart.
- **Static and dynamic signs** — held poses (most letters/digits) and
  movements (J, Z, most whole-word signs) are handled by two specialised,
  independently retrainable model heads, auto-routed by measured hand
  motion.
- **Stability gating** so holding a sign gives you one letter, not thirty —
  debounces the raw prediction stream into discrete, deliberate commits.
- **Sentence building** with word-break detection (hands leave frame → space
  after a pause), backspace/space/clear control gestures, and undo.
- **Left-handed signers** — every capture is mirror-augmented automatically.
- **114 tests**, runnable with or without pytest, using synthetic hands so
  they need no camera and no downloaded model.
- **A `doctor` command** that checks every dependency and tells you exactly
  what to fix, rather than a stack trace.

## Quickstart

```bash
cd isl-sign-recognition
pip install -r requirements.txt

# Step 1 - run this first. Current mediapipe (0.10.31+) ships without the
# old bundled hand model, so a one-time download is needed:
python -m isl doctor --fetch-model

# Step 2 - check everything else (camera, packages) is in order:
python -m isl doctor

# Step 3 - teach it your hands: the alphabet, digits, and a rest pose.
# About 10-15 minutes, walks you through each sign with a countdown.
python -m isl enroll --labels "__NOTHING__,A-Z,digits"

# Step 4 - go
python -m isl run
```

`enroll` trains automatically once it finishes recording. To train from a
dataset instead of (or as well as) your own recordings, see
[docs/DATASETS.md](docs/DATASETS.md) — `ingest` takes a folder laid out as
`<label>/<image-or-video files>`, or a zip in that layout.

If you install the package (`pip install -e .`), an `isl` console command
is also available — `isl run` works the same as `python -m isl run`.

## Browser app (everything in one page)

```bash
pip install -r requirements.txt      # includes Flask
python -m isl web                    # opens http://127.0.0.1:5000
```

Every feature is available from the browser, using your webcam through the
page (the browser asks for permission once). The video never leaves your
computer: frames go only to the Python app you just started.

| Tab | What it does |
|---|---|
| **Live** | Real-time recognition with the hand skeleton drawn over your video, the current sign, confidence, a "hold steady" bar, the top 3 guesses, and the sentence being built (space / backspace / undo / clear / copy / download). Switch between auto, static-only and dynamic-only, and tune the stability gate with sliders while you watch. |
| **Enroll** | Guided recording from the browser: pick signs from presets (`A-Z`, digits, words…), a CLI-style spec, or your own custom sign; countdown, progress bar, skip / redo / stop. Progress is saved after every sign. |
| **Upload** | Drag in photos, videos, a folder, or a zip (one folder per sign), or choose files and say which sign they show. Reports how often a hand was found per sign and warns about weak classes. Optionally retrains straight away. |
| **Data** | Every sample, by head, by sign and by source. Delete a sign, the last 10 samples, or everything from one source (e.g. all mirrored copies). Export CSV. A coverage grid shows which of the 100 inventory signs you have recorded. |
| **Train** | Trains both heads in the background and shows held-out accuracy, per-sign precision/recall/F1 (weakest first) and the most common mix-ups. The live recogniser picks up the new models immediately. |
| **System** | Environment checks, one-click download of the MediaPipe hand model, a browser camera test (resolution, frame rate, round-trip time) and version info. |

Things worth knowing:

* **Localhost only by default.** Browsers only allow the camera on
  `http://localhost` / `127.0.0.1` or HTTPS, so keep the default `--host`.
  Use `--port 5001` if 5000 is busy, `--no-browser` to skip opening a tab.
* **Dynamic signs and frame rate.** Movement signs are matched over a window
  of frames, so recording and recognising on the same setup gives the best
  accuracy. A slow computer sends fewer frames per second; if movements are
  missed, enrol them again in the browser, or lower *Movement needed to use
  the dynamic head* in Live > Tuning.
* **One thing at a time.** Training, importing and recording each lock the
  sample files while they run, so the app refuses (with a clear message) to
  start a second one rather than risk corrupting your data.
* **Same data as the command line.** The browser app reads and writes the
  same `data/` folder, so you can mix `enroll`, `ingest`, `train` and the
  web UI freely.

## Using the desktop live window (`python -m isl run`)

**Recognise mode** (default): sign in front of the camera; the sentence
builds along the bottom of the window.

| Key | Action |
|---|---|
| `T` | switch to train mode |
| `SPACE` | insert a space |
| `Backspace` | delete last character |
| `C` | clear the sentence |
| `U` | undo last commit |
| `S` | save the current sentence to `data/exports/` |
| `M` | cycle the active head: auto / static-only / dynamic-only |
| `R` | reload models from disk (after training from another terminal) |
| `H` | toggle the help overlay |
| `Q` / `Esc` | quit |

**Train mode** (press `T`): type a sign name — lowercase letters, digits, `_`,
`-` all go straight into the name — then press `Shift+R` once to start
recording (it's a toggle, so both hands stay free for a two-handed sign;
press it again to stop), then `Enter` to retrain and apply immediately.
`Shift+K` toggles between recording a static pose or a movement. `Shift+D`
deletes that sign's last 10 samples if a take went wrong. Every train-mode
shortcut (`R`/`T`/`H`/`K`/`D`/`Q`) requires Shift for exactly this reason —
so a sign named `HELLO` or `THANK_YOU` never has a letter you can't type.

Hands leaving the frame for about 1.5 seconds inserts a word-break space
automatically, so ordinary sentences don't need a dedicated space sign —
though one is registered (`__SPACE__`) for explicit control.

## Command reference

| Command | What it does |
|---|---|
| `isl doctor [--fetch-model]` | check the environment; download the hand model |
| `isl labels [--verbose] [--expand SPEC]` | list or inspect the ISL label inventory |
| `isl enroll --labels SPEC [options]` | guided webcam recording |
| `isl ingest [path] [options]` | train from images, videos, or a zip |
| `isl train` | (re)train both heads from whatever's in the stores |
| `isl run` | start the live recogniser |
| `isl stats` | show what's been recorded and the last training results |
| `isl export [--out DIR]` | dump the stores to CSV for inspection |
| `isl reset --stores\|--models\|--all` | delete data/models to start over |
| `isl config [--write-default]` | show or write the tunable settings file |

Label specs (used by `enroll`, `ingest --only`, `labels --expand`) accept
comma-separated ranges and group names: `A-Z`, `0-9`, `letters`, `digits`,
`words`, `controls`, `static`, `dynamic`, `all`, or explicit names like
`HELLO,THANK_YOU`.

## How training data flows in

```
webcam (enroll) ----\
                      \
images/video (ingest) --+--> data/stores/{static,dynamic}.npz --> isl train --> data/models/*.joblib
                      /                                                              |
live app 'T' mode ---/                                                               v
                                                                        hot-swapped into the
                                                                        running app
```

All three paths write to the same store format, so mixing webcam recordings
with an imported dataset is fine — `ingest` and `enroll` both add samples
rather than overwrite, unless you pass `--replace`.

## On "pretrained on all ISL signs"

This project does **not** ship pretrained weights, and it would be
dishonest to claim otherwise. There's no bundled ISL dataset here, and
fabricating one would produce a model that demos convincingly and then
fails on real hands. What it ships instead:

- a complete, tested pipeline that gets you to a working model in one of two
  ways: 10–15 minutes of guided webcam enrollment, or importing a public
  dataset (see [docs/DATASETS.md](docs/DATASETS.md) for specific ones, with
  what they cover and where to get them);
- an ISL-correct label inventory — two-handed alphabet with the documented
  hand-shape hints, digits, a 60-word starter lexicon, control gestures — so
  you're not starting from a blank list;
- a model architecture (kNN blended with an MLP) specifically chosen so a
  sign you just recorded is usable immediately, rather than needing a large
  dataset before it says anything useful.

A model trained on your own hands, camera, and lighting is also just more
accurate for your own use than a generic pretrained one would be — hand-pose
classifiers are notoriously sensitive to exactly those things.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module-by-module
breakdown, a data-flow diagram, and the reasoning behind the two-head,
kNN+MLP design.

## Testing

```bash
python tests/run_tests.py          # zero-dependency runner, all tests
python tests/run_tests.py features # just tests/test_features.py

# or, if you have pytest:
pytest -q
```

218 tests cover feature-extraction invariances (translation/scale
invariant, orientation preserved, mirroring is its own inverse), the
classifier (one-shot learning, persistence, input validation), the decoder
(stability gating, sentence assembly), ingestion (folder walking, zip
extraction, detection-rate reporting), the label inventory, and full
synthetic-hand-to-sentence integration — all without a camera or a
downloaded MediaPipe model, via a synthetic hand generator and a stub
landmarker. The web app has its own engine tests (enrollment state machine,
upload planning, background jobs, data edits) and HTTP-level tests through
Flask's test client.

An optional end-to-end test drives the real page in headless Chromium with a
fake camera (needs `pip install playwright && playwright install chromium`):

```bash
python tests/e2e_browser.py --shots ./shots   # writes a screenshot of every tab
```

## Configuration

`python -m isl config` prints every tunable (camera index, confidence
thresholds, stability-gate timing, augmentation settings, and more).
`python -m isl config --write-default` writes them to `data/config.json`,
which you can then hand-edit — no code changes needed to retune the system.
A few worth knowing about:

- `static_confidence` / `dynamic_confidence` — how sure a head must be
  before its prediction is even considered.
- `stable_frames` — how many consecutive agreeing frames commit a sign
  (higher = fewer false positives, slower to register).
- `motion_threshold` — how much hand movement routes a frame to the dynamic
  head instead of the static one.
- `auto_space_after_s` — how long hands must be absent before a word-break
  space is inserted.

## Troubleshooting

Run `python -m isl doctor` first — it checks the Python version, every
package, the MediaPipe backend, the camera, both data stores, and both
models, and prints a specific fix for whatever's wrong. A few common cases:

- **"Could not start a MediaPipe hand backend"** — expected on a fresh
  install with a current mediapipe; run
  `python -m isl doctor --fetch-model` (needs network access once).
- **Camera won't open** — another app may be holding it; close it, or pass
  `--camera 1` / `--camera 2` if you have more than one camera.
- **A sign misfires as another** — almost always a data problem, not a
  model problem. `python -m isl stats` shows sample counts per sign;
  classes under ~8 samples are flagged. Record more of the confused pair, or
  check `data/reports/static_report.txt` (written by `train`) for the exact
  confusion pairs.
- **Everything's slow** — lower `frame_width`/`frame_height` in
  `data/config.json`, or confirm you're on the Tasks backend
  (`python -m isl doctor` shows which one is active).

## License

MIT for the code — see [LICENSE](LICENSE). No pretrained weights or datasets
are bundled; if you train on a public dataset, that dataset's own license
governs the resulting model.

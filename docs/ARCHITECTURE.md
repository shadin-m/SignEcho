# Architecture

## Data flow, frame by frame

```
webcam frame
     |
     v
landmarks.py  ->  FrameObservation (21 points x up to 2 hands, aspect-corrected,
     |             fixed left/right slots)
     |
     +--------------------------+
     |                          |
     v                          v
features.py                features.py
static_features()          motion_features() -> rolling buffer -> sequence_features()
     |                          |
     v                          v
model.py                   model.py
static head                dynamic head
(kNN + MLP)                 (kNN + MLP)
     |                          |
     +------------+-------------+
                  |
                  v   recognizer.py routes by measured motion energy
           decoder.py
           StabilityGate -> SentenceBuilder
                  |
                  v
          text on screen (realtime.py)
```

## Module responsibilities

- **`config.py`** — every tunable constant behind one `Settings` dataclass,
  overridable via `data/config.json` with no code changes.
- **`labels.py`** — the ISL label inventory: digits, the two-handed alphabet
  (with the documented hand-shape hint for each letter), a starter word
  lexicon, and control gestures (space/backspace/clear/nothing). Pure data,
  no ML.
- **`landmarks.py`** — the MediaPipe wrapper. Two backends (the modern Tasks
  API, and the legacy `solutions` API where it's still available),
  auto-selected. Normalises coordinates for frame aspect ratio and assigns
  hands to fixed slots so a two-handed sign's feature vector is consistent
  frame to frame regardless of which hand MediaPipe happened to detect
  first.
- **`features.py`** — landmarks to fixed-width vectors. Static (168-dim by
  default): pose only, translation- and scale-invariant, orientation
  preserved (ISL letters differ by orientation, so that invariance would be
  wrong). Sequence (467-dim by default): a resampled motion path plus
  velocities, position-invariant. Also owns mirror augmentation
  (`mirror_frame`, for left-handed signers) and Gaussian jitter.
- **`dataset.py`** — `SampleStore`: an editable, `.npz`-backed, growable set
  of labelled feature vectors, with per-sample provenance (webcam / image
  path / video path / mirror / jitter) so a bad import can be found and
  removed without touching anything else.
- **`model.py`** — `SignClassifier`: a kNN head (usable from one example)
  blended with an MLP head (takes over as data accumulates), with a
  stratified fit, a persistence format that refuses to load under a
  mismatched feature layout, and top-k probabilities for the live HUD.
- **`train.py`** — orchestrates fitting plus a stratified holdout
  evaluation, a per-class precision/recall report, and the most common
  confusion pairs, for both heads.
- **`ingest.py`** — bulk import from a folder-per-label of images or videos,
  or a zip of the same. Reports a detection rate per class, because a class
  MediaPipe can't find a hand in most of the time is a data problem worth
  seeing before you train on it.
- **`enroll.py`** — the guided webcam capture wizard: per-sign countdown,
  the ISL hint on screen, redo/skip, automatic mirroring.
- **`decoder.py`** — `StabilityGate` (turns a noisy 30fps label stream into
  discrete, deliberate commits) and `SentenceBuilder` (turns commits into
  text: control gestures, word-break-on-hands-away, undo).
- **`recognizer.py`** — ties it together: extracts features from a frame,
  routes between the static/dynamic heads by measured hand motion, runs the
  gate, updates the sentence. Usable headless (no OpenCV window needed) from
  a script or a server.
- **`realtime.py`** — the OpenCV live app: recognise mode, plus an in-app
  train mode that retrains and hot-swaps a model into the running
  recognizer without a restart.
- **`overlay.py`** — all OpenCV drawing, kept separate so restyling the HUD
  can't accidentally touch recognition logic.
- **`doctor.py`** — environment diagnostics with a specific fix suggested
  for each failure.
- **`__main__.py`** — the CLI that wires all of the above together.

## Why two model heads instead of one

A single sequence model could in principle cover both held poses and
movements. Two specialised heads were used instead because:

- most signs (most letters, most digits) are held poses with no temporal
  structure — running them through a sequence model wastes capacity and adds
  latency for no benefit;
- routing by measured motion energy is simple, fast, and visible — the live
  app's HUD shows exactly which head produced a given prediction and why;
- the heads retrain independently — adding a new static letter never
  requires touching movement data, and vice versa.

## Why a blended kNN + MLP instead of just one

A single neural net is accurate at scale but useless until you've collected
a lot of data, which would make "teach it a new sign right now" — the live
app's train mode — feel broken. A nearest-neighbour model is the opposite:
correct from the first example, but it plateaus quickly. `SignClassifier`
runs both and blends their probabilities, with the kNN carrying the
prediction alone below `min_samples_for_mlp` samples (default 12) so an
under-trained net can't produce confident nonsense. This is what makes the
in-app retrain flow — type a name, toggle recording with Shift+R, press
Enter — actually usable within seconds rather than requiring a large batch
of examples first.

## Why coordinates are aspect-corrected and hand slots are fixed

MediaPipe normalises x and y independently to `[0, 1]`, which silently
distorts distances on a non-square frame (960x540, say) — a horizontal and
vertical gap of "0.1" would represent different real distances. Every
feature extractor in this project rescales x by the frame's aspect ratio
before computing anything, so a distance in feature space means the same
thing in both directions.

Separately, MediaPipe's per-frame hand list has no guaranteed order — it can
hand you `[left, right]` in one frame and `[right, left]` in the next.
`landmarks.py` sorts detections into fixed `(right, left)` slots by their
reported handedness before any features are computed, which matters
specifically for a two-handed alphabet: without it, the same physical sign
could land in two different places in the feature vector from one frame to
the next, and no classifier would learn it reliably.

## The browser app (`isl/web/`)

```
browser tab                                  Python (python -m isl web)
-----------                                  --------------------------
<video> (getUserMedia)
  -> canvas -> JPEG (<=640 px wide)  POST /api/recognize  ->  engine.recognize()
                                                              flip (as the CLI does)
                                                              -> Recognizer.process()
  draw skeleton, label, sentence    <- JSON ------------------  hands, label, top-3, text
```

* `engine.py` holds all behaviour as plain methods returning JSON-ready
  dicts and imports no web framework, so it is tested directly with the same
  synthetic-hand stub as the rest of the suite. `server.py` is a thin Flask
  skin (routes, JSON errors, upload limits).
* `enrollment.py` is the browser version of the enrollment wizard. The camera
  lives in the page, so control is inverted: the page streams frames, the
  server feeds each detection into a state machine and the page renders the
  returned state (countdown, hold/perform, progress). Recording rules are the
  same as the CLI, so samples are interchangeable.
* **Mirroring parity.** The server flips frames and tells MediaPipe the image
  is mirrored exactly as `realtime.py` does, so models trained at the terminal
  work in the browser and vice versa. Landmarks are returned as fractions of
  the flipped frame, which lines up with the mirrored `<video>`.
* **Timestamps.** One strictly increasing millisecond clock is shared by live
  recognition and enrollment (MediaPipe VIDEO mode raises on repeats).
* **Concurrency.** One lock guards the recogniser and store edits. Training,
  importing uploads and downloading the hand model run as background *jobs*
  the page polls. Only one job runs at a time, and nothing that edits the
  sample files can run during a job or a recording session (HTTP 409 with an
  explanation).
* **Uploads** are staged in a temp folder as `<sign>/<file>` (a file's sign
  is its parent folder, or the one the user typed), then handed to the same
  `ingest_path` the CLI uses; zip extraction keeps its path-traversal guard.
* **Frontend.** Plain HTML/CSS/JS with no build step and no external requests
  (it works offline). All dynamic text is inserted as text nodes, never HTML.

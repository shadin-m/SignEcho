"""The live application.

Two modes in one window.

**Recognise** (default) runs the pipeline and builds a sentence on screen from
whatever you sign.

**Train** (press ``T``) lets you teach a sign without leaving the app: type its
name, press ``SHIFT+R`` once to start recording (it toggles - press it again
to stop, so both hands stay free for a two-handed sign), then ``ENTER`` to
retrain. The new model is swapped in immediately - no restart, no separate
script. This is the "real-time training" path, and it is why the classifier
blends a nearest-neighbour head: a sign you recorded ten seconds ago is
already recognisable.

Train-mode letter shortcuts (R/T/H/K/D/Q) all require Shift. Plain lowercase
always types into the sign name instead - otherwise a sign named HELLO or
THANK_YOU would have letters you could never type.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import (
    DYNAMIC_MODEL,
    DYNAMIC_STORE,
    EXPORT_DIR,
    SETTINGS,
    STATIC_MODEL,
    STATIC_STORE,
    Settings,
    ensure_dirs,
)
from .dataset import SampleStore
from .features import (
    FEATURE_DIM,
    mirror_frame,
    sequence_dim,
    sequence_features,
    static_features,
)
from .labels import Kind, get
from .landmarks import MonotonicClock
from .model import SignClassifier
from .recognizer import Recognizer
from . import overlay

ESC = 27
ENTER_KEYS = (13, 10)
BACKSPACE_KEYS = (8, 127)

HELP_ROWS_RECOGNISE = [
    ("T", "switch to train mode"),
    ("SPACE", "insert a space"),
    ("BKSP", "delete last character"),
    ("C", "clear the sentence"),
    ("U", "undo last commit"),
    ("S", "save transcript to data/exports"),
    ("M", "cycle head: auto / static / dynamic"),
    ("R", "reload models from disk"),
    ("H", "hide this help"),
    ("Q", "quit"),
]

HELP_ROWS_TRAIN = [
    ("type", "enter the sign name (a-z, 0-9, _, - ; case-insensitive)"),
    ("SHIFT+R", "start / stop recording (it's a toggle, not a hold)"),
    ("ENTER", "retrain and apply immediately"),
    ("SHIFT+D", "delete this sign's last 10 samples"),
    ("SHIFT+K", "toggle static / dynamic for this sign"),
    ("SHIFT+T", "back to recognise mode"),
    ("SHIFT+H", "hide this help"),
    ("SHIFT+Q", "quit"),
]


@dataclass
class AppState:
    mode: str = "recognise"          # "recognise" | "train"
    head: str = "auto"               # "auto" | "static" | "dynamic"
    show_help: bool = False
    label_buffer: str = ""
    train_kind: str = "static"
    recording: bool = False
    toast: str = ""
    toast_colour: tuple = overlay.GOOD
    toast_until: float = 0.0
    fps: deque = field(default_factory=lambda: deque(maxlen=30))

    def say(self, message: str, colour=overlay.GOOD, seconds: float = 2.0) -> None:
        self.toast = message
        self.toast_colour = colour
        self.toast_until = time.time() + seconds


class LiveApp:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        camera: int | None = None,
        landmarker=None,
        static_store_path: Path | None = None,
        dynamic_store_path: Path | None = None,
        static_model_path: Path | None = None,
        dynamic_model_path: Path | None = None,
        export_dir: Path | None = None,
    ) -> None:
        self.settings = settings or SETTINGS
        if camera is not None:
            self.settings.camera_index = camera
        ensure_dirs()

        self._static_store_path = Path(static_store_path or STATIC_STORE)
        self._dynamic_store_path = Path(dynamic_store_path or DYNAMIC_STORE)
        self._static_model_path = Path(static_model_path or STATIC_MODEL)
        self._dynamic_model_path = Path(dynamic_model_path or DYNAMIC_MODEL)
        self._export_dir = Path(export_dir or EXPORT_DIR)

        self.state = AppState()
        self.recognizer = Recognizer(
            self.settings,
            require_model=False,
            landmarker=landmarker,
            static_model=self._static_model_path,
            dynamic_model=self._dynamic_model_path,
        )
        self.static_store = SampleStore.load(self._static_store_path, FEATURE_DIM, "static")
        self.dynamic_width = sequence_dim(self.settings.sequence_keyframes)
        self.dynamic_store = SampleStore.load(
            self._dynamic_store_path, self.dynamic_width, "dynamic"
        )

        if not self.recognizer.ready:
            self.state.mode = "train"
            self.state.show_help = True
            self.state.say("No model yet - teach me a sign", overlay.WARN, 4.0)

    # -- main loop --------------------------------------------------------

    def run(self) -> None:
        import cv2

        capture = cv2.VideoCapture(self.settings.camera_index)
        if not capture.isOpened():
            raise RuntimeError(
                f"could not open camera {self.settings.camera_index}. "
                "Close other apps using the webcam, or try --camera 1."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)

        window = "ISL sign recognition"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, self.settings.frame_width, self.settings.frame_height)

        clock = MonotonicClock()
        last_tick = time.perf_counter()

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    self.state.say("camera dropped a frame", overlay.BAD, 1.0)
                    continue
                if self.settings.mirror_preview:
                    frame = cv2.flip(frame, 1)

                timestamp_ms = clock.now_ms()
                now = time.time()
                observation = self.recognizer.observe(frame, timestamp_ms)
                self.recognizer.push_motion(observation)

                if self.state.mode == "recognise" and self.recognizer.ready:
                    prediction = self.recognizer.classify(observation, now)
                else:
                    prediction = None

                if self.state.mode == "train" and self.state.recording:
                    self._record_frame(observation)

                self._draw(frame, observation, prediction)

                tick = time.perf_counter()
                self.state.fps.append(1.0 / max(tick - last_tick, 1e-6))
                last_tick = tick

                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if self._handle_key(key) == "quit":
                    break
        finally:
            self._persist()
            self.recognizer.close()
            capture.release()
            cv2.destroyAllWindows()

    # -- input ------------------------------------------------------------

    def _handle_key(self, key: int) -> str | None:
        if key == 255 or key == -1:
            return None
        if self.state.mode == "train":
            return self._handle_train_key(key)
        return self._handle_recognise_key(key)

    def _handle_recognise_key(self, key: int) -> str | None:
        sentence = self.recognizer.sentence
        if key in (ord("q"), ESC):
            return "quit"
        if key == ord("h"):
            self.state.show_help = not self.state.show_help
        elif key == ord("t"):
            self.state.mode = "train"
            self.state.say("train mode - type a sign name", overlay.ACCENT)
        elif key == ord(" "):
            sentence.space()
        elif key in BACKSPACE_KEYS:
            sentence.backspace()
        elif key == ord("c"):
            sentence.clear()
            self.state.say("cleared")
        elif key == ord("u"):
            self.state.say("undone" if sentence.undo() else "nothing to undo", overlay.MUTED)
        elif key == ord("s"):
            self._export_transcript()
        elif key == ord("m"):
            order = ["auto", "static", "dynamic"]
            self.state.head = order[(order.index(self.state.head) + 1) % len(order)]
            self._apply_head_mode()
            self.state.say(f"head: {self.state.head}", overlay.ACCENT)
        elif key == ord("r"):
            self.recognizer.reload_models()
            self.state.say("models reloaded", overlay.GOOD)
        return None

    def _handle_train_key(self, key: int) -> str | None:
        # Every letter shortcut here requires Shift (its uppercase code) so
        # that no letter is ever unreachable when typing a sign name - a sign
        # named HELLO, THANK_YOU, or DOCTOR needs its h/t/d typeable too.
        # Plain lowercase always falls through to the character branch below.
        if key in (ord("Q"), ESC):
            return "quit"
        if key in ENTER_KEYS:
            self._retrain()
            return None
        if key in BACKSPACE_KEYS:
            self.state.label_buffer = self.state.label_buffer[:-1]
            return None
        if key == ord("R"):
            self.state.recording = not self.state.recording
            if self.state.recording:
                self.recognizer.clear_buffer()
            self.state.say(
                "recording..." if self.state.recording else "paused",
                overlay.GOOD if self.state.recording else overlay.MUTED,
            )
            return None
        if key == ord("T"):
            self.state.mode = "recognise"
            self.state.recording = False
            self.state.say("recognise mode", overlay.ACCENT)
            return None
        if key == ord("H"):
            self.state.show_help = not self.state.show_help
            return None
        if key == ord("K"):
            self.state.train_kind = "dynamic" if self.state.train_kind == "static" else "static"
            self.state.say(f"recording as {self.state.train_kind}", overlay.ACCENT)
            return None
        if key == ord("D"):
            self._delete_recent()
            return None

        char = chr(key) if 32 <= key < 127 else ""
        if char and (char.isalnum() or char in "_-"):
            self.state.label_buffer += char.upper()
        return None

    # -- training ---------------------------------------------------------

    @property
    def _current_label(self) -> str:
        return self.state.label_buffer.strip()

    def _record_frame(self, observation) -> None:
        label = self._current_label
        if not label:
            self.state.recording = False
            self.state.say("type a sign name first", overlay.WARN)
            return

        if self.state.train_kind == "dynamic":
            track = self.recognizer.motion_track
            if track.shape[0] >= self.settings.sequence_length:
                self.dynamic_store.add(
                    sequence_features(track, self.settings.sequence_keyframes), label, "webcam"
                )
                self.recognizer.clear_buffer()
            return

        if not observation.any and label != "__NOTHING__":
            return
        self.static_store.add(static_features(observation), label, "webcam")
        if self.settings.augment_mirror and observation.any:
            self.static_store.add(static_features(mirror_frame(observation)), label, "mirror")

    def _delete_recent(self) -> None:
        label = self._current_label
        if not label:
            return
        store = self.dynamic_store if self.state.train_kind == "dynamic" else self.static_store
        removed = store.remove_last(label, 10)
        self.state.say(f"removed {removed} samples of {label}", overlay.WARN)

    def _retrain(self) -> None:
        kind = self.state.train_kind
        store = self.dynamic_store if kind == "dynamic" else self.static_store
        width = self.dynamic_width if kind == "dynamic" else FEATURE_DIM
        path = self._dynamic_model_path if kind == "dynamic" else self._static_model_path

        if len(store.labels) < 2:
            self.state.say("need at least 2 different signs to train", overlay.WARN, 3.0)
            return

        X, y = store.arrays()
        model = SignClassifier(kind, width, self.settings)
        try:
            report = model.fit(X, y)
        except ValueError as exc:
            self.state.say(str(exc)[:60], overlay.BAD, 4.0)
            return

        model.save(path)
        store.save(self._dynamic_store_path if kind == "dynamic" else self._static_store_path)
        self.recognizer.attach(model)
        self.state.say(
            f"{kind}: {report.classes} signs, {report.samples} samples, "
            f"{report.train_accuracy:.0%}",
            overlay.GOOD,
            3.0,
        )
        self.state.mode = "recognise"
        self.state.recording = False

    def _apply_head_mode(self) -> None:
        """Force one head on or off without reloading from disk."""
        if self.state.head == "static":
            self._stashed_dynamic = getattr(self, "_stashed_dynamic", self.recognizer.dynamic_model)
            self.recognizer.dynamic_model = None
        elif self.state.head == "dynamic":
            self._stashed_static = getattr(self, "_stashed_static", self.recognizer.static_model)
            self.recognizer.static_model = None
        else:
            if getattr(self, "_stashed_dynamic", None) is not None:
                self.recognizer.dynamic_model = self._stashed_dynamic
            if getattr(self, "_stashed_static", None) is not None:
                self.recognizer.static_model = self._stashed_static
            self.recognizer.reload_models()

    # -- output -----------------------------------------------------------

    def _export_transcript(self) -> None:
        text = self.recognizer.sentence.display.strip()
        if not text:
            self.state.say("nothing to save", overlay.MUTED)
            return
        self._export_dir.mkdir(parents=True, exist_ok=True)
        path = self._export_dir / f"transcript_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        path.write_text(text + "\n", encoding="utf-8")
        self.state.say(f"saved {path.name}", overlay.GOOD)

    def _persist(self) -> None:
        if self.static_store.dirty:
            self.static_store.save(self._static_store_path)
        if self.dynamic_store.dirty:
            self.dynamic_store.save(self._dynamic_store_path)

    # -- drawing ----------------------------------------------------------

    def _draw(self, frame: np.ndarray, observation, prediction) -> None:
        overlay.draw_observation(frame, observation)
        fps = sum(self.state.fps) / len(self.state.fps) if self.state.fps else 0.0

        if self.state.mode == "train":
            self._draw_train(frame, observation, fps)
        else:
            self._draw_recognise(frame, prediction, fps)

        if self.state.show_help:
            rows = HELP_ROWS_TRAIN if self.state.mode == "train" else HELP_ROWS_RECOGNISE
            overlay.help_panel(frame, rows, f"{self.state.mode} mode")

        if self.state.toast and time.time() < self.state.toast_until:
            overlay.toast(frame, self.state.toast, self.state.toast_colour)

    def _draw_recognise(self, frame: np.ndarray, prediction, fps: float) -> None:
        heads = []
        if self.recognizer.static_model is not None:
            heads.append(f"static:{self.recognizer.static_model.n_classes}")
        if self.recognizer.dynamic_model is not None:
            heads.append(f"dynamic:{self.recognizer.dynamic_model.n_classes}")
        overlay.top_bar(
            frame,
            f"RECOGNISE   {' '.join(heads) or 'no model'}   head={self.state.head}",
            f"{fps:4.0f} fps   H help",
        )

        if prediction is not None and prediction.top:
            self._draw_prediction_panel(frame, prediction)

        lines = self.recognizer.sentence.wrapped(self._caption_width(frame))
        overlay.caption_box(frame, lines[-3:], title="OUTPUT")

    def _draw_prediction_panel(self, frame: np.ndarray, prediction) -> None:
        x, y, w = 16, 52, 300
        overlay.panel(frame, x, y, w, 24 + 30 * len(prediction.top) + 16)
        threshold = (
            self.settings.dynamic_confidence if prediction.source == "dynamic"
            else self.settings.static_confidence
        )
        overlay.text(
            frame,
            f"{prediction.source}   motion {prediction.motion:.3f}",
            x + 12, y + 20, 0.46, overlay.MUTED,
        )
        for i, (label, score) in enumerate(prediction.top):
            row_y = y + 42 + 30 * i
            colour = overlay.confidence_colour(score, threshold) if i == 0 else overlay.MUTED
            overlay.text(frame, label, x + 12, row_y, 0.58 if i == 0 else 0.48, colour,
                         2 if i == 0 else 1)
            overlay.text(frame, f"{score:.0%}", x + w - 56, row_y, 0.48, colour)
            overlay.progress_bar(frame, x + 12, row_y + 6, w - 90, 4, score, colour)

        overlay.progress_bar(
            frame, x + 12, y + 42 + 30 * len(prediction.top) + 2, w - 24, 6,
            prediction.gate_progress, overlay.ACCENT,
        )

    def _draw_train(self, frame: np.ndarray, observation, fps: float) -> None:
        label = self._current_label
        store = self.dynamic_store if self.state.train_kind == "dynamic" else self.static_store
        count = store.count(label) if label else 0

        overlay.top_bar(
            frame,
            f"TRAIN [{self.state.train_kind}]   sign: {label or '_'}   samples: {count}",
            f"{fps:4.0f} fps   H help",
            overlay.ACCENT,
        )

        hint = get(label).hint if label else "Type the sign name, then SHIFT+R to start recording."
        status = "RECORDING" if self.state.recording else "paused - press SHIFT+R"
        colour = overlay.GOOD if self.state.recording else overlay.MUTED

        x, y, w = 16, 52, 340
        overlay.panel(frame, x, y, w, 96)
        overlay.text(frame, status, x + 12, y + 26, 0.6, colour, 2)
        overlay.text(frame, f"hands in frame: {observation.count}", x + 12, y + 50, 0.46,
                     overlay.MUTED)
        overlay.text(
            frame,
            f"total: {len(store)} samples / {len(store.labels)} signs",
            x + 12, y + 72, 0.46, overlay.MUTED,
        )

        overlay.caption_box(frame, [hint], title="ISL hint", scale=0.6)

    @staticmethod
    def _caption_width(frame: np.ndarray) -> int:
        return max(16, int((frame.shape[1] - 48) / 16))


def run(settings: Settings | None = None, camera: int | None = None) -> None:
    LiveApp(settings, camera=camera).run()

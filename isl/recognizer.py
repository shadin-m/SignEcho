"""The full recognition pipeline, independent of any user interface.

``Recognizer.process(frame)`` takes a BGR image and returns a
:class:`Prediction`. It handles the routing between the two heads:

* a rolling buffer of motion descriptors measures how much the hands are
  actually moving;
* below ``motion_threshold`` the pose is held, so the **static** head decides;
* above it, the **dynamic** head gets first refusal and the static head is the
  fallback if the dynamic head is not confident.

Use it from the bundled OpenCV app, a Flask server, a notebook - anything.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import (
    DYNAMIC_MODEL,
    SETTINGS,
    STATIC_MODEL,
    Settings,
)
from .decoder import Commit, SentenceBuilder, StabilityGate
from .features import (
    FEATURE_DIM,
    motion_energy,
    motion_features,
    sequence_dim,
    sequence_features,
    static_features,
)
from .landmarks import FrameObservation, HandLandmarker
from .model import SignClassifier


@dataclass
class Prediction:
    """What the recogniser thinks is happening right now."""

    observation: FrameObservation
    label: str | None = None
    confidence: float = 0.0
    source: str = "none"  # "static" | "dynamic" | "none"
    top: list[tuple[str, float]] = field(default_factory=list)
    motion: float = 0.0
    commit: Commit | None = None
    gate_progress: float = 0.0

    @property
    def hands(self) -> int:
        return self.observation.count


class Recognizer:
    """Landmarks in, text out."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        static_model: Path | None = None,
        dynamic_model: Path | None = None,
        landmarker: HandLandmarker | None = None,
        mirror_preview: bool | None = None,
        require_model: bool = True,
    ) -> None:
        self.settings = settings or SETTINGS
        self.mirror_preview = (
            self.settings.mirror_preview if mirror_preview is None else mirror_preview
        )
        self.landmarker = landmarker or HandLandmarker(
            self.settings, static=False, preview_is_mirrored=self.mirror_preview
        )

        self.static_model = self._maybe_load(static_model or STATIC_MODEL)
        self.dynamic_model = self._maybe_load(dynamic_model or DYNAMIC_MODEL)

        if require_model and self.static_model is None and self.dynamic_model is None:
            raise FileNotFoundError(
                "No trained model found.\n"
                "  1. record some signs:  python -m isl enroll --labels A-Z\n"
                "     or import images:   python -m isl ingest --images data/raw\n"
                "  2. train:              python -m isl train"
            )

        self.gate = StabilityGate(
            stable_frames=self.settings.stable_frames,
            min_confidence=self.settings.static_confidence,
            cooldown_s=self.settings.commit_cooldown_s,
            repeat_requires_break=self.settings.repeat_requires_break,
        )
        self.sentence = SentenceBuilder(auto_space_after_s=self.settings.auto_space_after_s)

        self._motion_buffer: deque[np.ndarray] = deque(maxlen=self.settings.sequence_length)
        self._frame_index = 0

    # -- setup ------------------------------------------------------------

    def _maybe_load(self, path: Path) -> SignClassifier | None:
        try:
            return SignClassifier.load(path, self.settings)
        except FileNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001 - a stale model must not be fatal
            print(f"[recognizer] ignoring {Path(path).name}: {exc}")
            return None

    def reload_models(self) -> None:
        """Pick up models retrained while the app is running."""
        self.static_model = self._maybe_load(STATIC_MODEL)
        self.dynamic_model = self._maybe_load(DYNAMIC_MODEL)
        self.gate.reset()

    def attach(self, model: SignClassifier) -> None:
        """Swap in a freshly fitted model without touching disk."""
        if model.kind == "dynamic":
            self.dynamic_model = model
        else:
            self.static_model = model
        self.gate.reset()

    @property
    def ready(self) -> bool:
        return self.static_model is not None or self.dynamic_model is not None

    @property
    def sequence_width(self) -> int:
        return sequence_dim(self.settings.sequence_keyframes)

    # -- per frame --------------------------------------------------------

    def observe(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> FrameObservation:
        import time as _time
        if timestamp_ms is None:
            # Use wall-clock time so timestamps are always strictly increasing
            # regardless of how fast the loop runs. MediaPipe Tasks VIDEO mode
            # raises ValueError if it ever receives a non-monotonic timestamp.
            if not hasattr(self, "_t0"):
                self._t0 = _time.perf_counter()
            timestamp_ms = int((_time.perf_counter() - self._t0) * 1000) + 1
        self._frame_index += 1
        return self.landmarker.detect(frame_bgr, timestamp_ms)

    def push_motion(self, observation: FrameObservation) -> None:
        self._motion_buffer.append(motion_features(observation))

    @property
    def motion_track(self) -> np.ndarray:
        if not self._motion_buffer:
            return np.zeros((0, motion_features(FrameObservation.empty()).shape[0]), dtype=np.float32)
        return np.stack(self._motion_buffer)

    def current_sequence(self) -> np.ndarray | None:
        """Sequence vector for the current buffer, or ``None`` if too short."""
        track = self.motion_track
        if track.shape[0] < max(4, self.settings.sequence_keyframes // 2):
            return None
        return sequence_features(track, self.settings.sequence_keyframes)

    def current_static(self, observation: FrameObservation) -> np.ndarray:
        return static_features(observation)

    def clear_buffer(self) -> None:
        self._motion_buffer.clear()

    # -- the main entry point ---------------------------------------------

    def process(self, frame_bgr: np.ndarray, now: float, timestamp_ms: int | None = None) -> Prediction:
        observation = self.observe(frame_bgr, timestamp_ms)
        self.push_motion(observation)
        return self.classify(observation, now)

    def classify(self, observation: FrameObservation, now: float) -> Prediction:
        """Classify an already-extracted observation and advance the decoder."""
        energy = motion_energy(self.motion_track)
        prediction = Prediction(observation=observation, motion=energy)

        if not observation.any:
            self.gate.push(None, 0.0, now)
            self.sentence.observe_hands(False, now)
            prediction.gate_progress = self.gate.progress
            return prediction

        self.sentence.observe_hands(True, now)

        static_guess: tuple[str, float, list[tuple[str, float]]] | None = None
        dynamic_guess: tuple[str, float, list[tuple[str, float]]] | None = None

        if self.static_model is not None:
            vec = static_features(observation)
            top = self.static_model.top_k(vec, 3)
            static_guess = (top[0][0], top[0][1], top)

        moving = energy >= self.settings.motion_threshold
        if self.dynamic_model is not None and moving:
            seq = self.current_sequence()
            if seq is not None and seq.shape[0] == self.dynamic_model.feature_dim:
                top = self.dynamic_model.top_k(seq, 3)
                dynamic_guess = (top[0][0], top[0][1], top)

        chosen, source = None, "none"
        if dynamic_guess and dynamic_guess[1] >= self.settings.dynamic_confidence:
            chosen, source = dynamic_guess, "dynamic"
        elif static_guess and not moving:
            chosen, source = static_guess, "static"
        elif static_guess and dynamic_guess is None:
            # Moving, but no dynamic head is trained - fall back to the pose.
            chosen, source = static_guess, "static"

        if chosen is not None:
            prediction.label, prediction.confidence, prediction.top = chosen
            prediction.source = source
            threshold = (
                self.settings.dynamic_confidence if source == "dynamic"
                else self.settings.static_confidence
            )
            self.gate.min_confidence = threshold
            commit = self.gate.push(prediction.label, prediction.confidence, now)
            if commit is not None:
                commit.source = source
                self.sentence.apply(commit)
                prediction.commit = commit
                if source == "dynamic":
                    self.clear_buffer()
        else:
            self.gate.push(None, 0.0, now)

        prediction.gate_progress = self.gate.progress
        return prediction

    # -- teardown ---------------------------------------------------------

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self) -> "Recognizer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def feature_widths(settings: Settings | None = None) -> dict[str, int]:
    s = settings or SETTINGS
    return {"static": FEATURE_DIM, "dynamic": sequence_dim(s.sequence_keyframes)}

"""Guided webcam enrollment.

This is how the system gets its model. It walks label by label through a list
you choose, shows the ISL hint for each one, counts you in, then records a
burst of samples while you hold (or perform) the sign.

Recording a signer's own hands is not a fallback for "real" training data - it
is what makes the recogniser accurate for that signer, in that room, under that
lighting. Fifteen minutes here beats a generic model trained on someone else.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import (
    DYNAMIC_STORE,
    SETTINGS,
    STATIC_STORE,
    Settings,
    ensure_dirs,
)
from .dataset import SampleStore
from .features import (
    FEATURE_DIM,
    mirror_frame,
    motion_features,
    sequence_dim,
    sequence_features,
    static_features,
)
from .labels import Kind, get
from .landmarks import HandLandmarker, MonotonicClock
from . import overlay

ESC = 27


@dataclass
class EnrollResult:
    recorded: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    aborted: bool = False

    def format(self) -> str:
        if not self.recorded:
            return "nothing recorded"
        total = sum(self.recorded.values())
        lines = [f"recorded {total} samples across {len(self.recorded)} signs"]
        for label, count in sorted(self.recorded.items()):
            lines.append(f"  {label:<16}{count:>5}")
        if self.skipped:
            lines.append("  skipped: " + ", ".join(self.skipped))
        if self.aborted:
            lines.append("  (stopped early - progress above is saved)")
        return "\n".join(lines)


class EnrollmentSession:
    """Runs the capture loop for a list of labels."""

    def __init__(
        self,
        labels: list[str],
        *,
        samples: int = 40,
        takes: int = 8,
        settings: Settings | None = None,
        mirror: bool | None = None,
        replace: bool = False,
        countdown_s: float = 3.0,
    ) -> None:
        self.labels = labels
        self.samples = max(1, samples)
        self.takes = max(1, takes)
        self.settings = settings or SETTINGS
        self.mirror = self.settings.augment_mirror if mirror is None else mirror
        self.replace = replace
        self.countdown_s = countdown_s

        ensure_dirs()
        self.static_store = SampleStore.load(STATIC_STORE, FEATURE_DIM, "static")
        self.dynamic_width = sequence_dim(self.settings.sequence_keyframes)
        self.dynamic_store = SampleStore.load(DYNAMIC_STORE, self.dynamic_width, "dynamic")
        self.result = EnrollResult()
        self._clock = MonotonicClock()

    # -- capture ----------------------------------------------------------

    def run(self) -> EnrollResult:
        import cv2

        capture = cv2.VideoCapture(self.settings.camera_index)
        if not capture.isOpened():
            raise RuntimeError(
                f"could not open camera {self.settings.camera_index}. "
                "Close anything else using the webcam, or pass --camera 1."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)

        landmarker = HandLandmarker(
            self.settings, static=False, preview_is_mirrored=self.settings.mirror_preview
        )
        window = "ISL enrollment"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        # One clock for the whole session (see MonotonicClock): a clock restarted
        # for each sign would go backwards at the start of every sign after the first.
        self._clock = MonotonicClock()

        try:
            for index, name in enumerate(self.labels):
                outcome = self._capture_label(capture, landmarker, window, name, index)
                if outcome == "quit":
                    self.result.aborted = True
                    break
        finally:
            landmarker.close()
            capture.release()
            cv2.destroyWindow(window)
            self._save()
        return self.result

    def _capture_label(self, capture, landmarker, window, name: str, index: int) -> str:
        import cv2

        label = get(name)
        dynamic = label.kind is Kind.DYNAMIC
        target = self.takes if dynamic else self.samples

        if self.replace:
            store = self.dynamic_store if dynamic else self.static_store
            store.remove_label(name)

        phase = "ready"
        phase_started = time.time()
        collected = 0
        track: list[np.ndarray] = []
        attempt_base = self.result.recorded.get(name, 0)  # rows stored before this attempt

        while True:
            ok, frame = capture.read()
            if not ok:
                return "quit"
            if self.settings.mirror_preview:
                frame = cv2.flip(frame, 1)

            timestamp_ms = self._clock.now_ms()
            observation = landmarker.detect(frame, timestamp_ms)
            overlay.draw_observation(frame, observation)

            now = time.time()
            elapsed = now - phase_started

            overlay.top_bar(
                frame,
                f"{index + 1}/{len(self.labels)}  sign: {name}"
                + ("   [dynamic]" if dynamic else ""),
                f"{collected}/{target} recorded",
                overlay.ACCENT,
            )

            if phase == "ready":
                remaining = self.countdown_s - elapsed
                if remaining > 0:
                    overlay.countdown(frame, str(int(remaining) + 1))
                else:
                    phase, phase_started = ("record", now)
                    track = []

            elif phase == "record":
                if dynamic:
                    track.append(motion_features(observation))
                    overlay.toast(frame, f"PERFORM  ({len(track)} frames)", overlay.ACCENT)
                    if len(track) >= self.settings.sequence_length:
                        collected += self._store_dynamic(name, track)
                        track = []
                        phase, phase_started = ("gap", now)
                else:
                    if observation.any or name == "__NOTHING__":
                        collected += self._store_static(name, observation)
                    overlay.toast(frame, "HOLD", overlay.GOOD)
                    if collected >= target:
                        phase, phase_started = ("done", now)

            elif phase == "gap":
                overlay.toast(frame, "reset your hands...", overlay.MUTED)
                if collected >= target:
                    phase, phase_started = ("done", now)
                elif elapsed > 1.2:
                    phase, phase_started = ("record", now)

            elif phase == "done":
                overlay.toast(frame, f"{name} done", overlay.GOOD)
                if elapsed > 0.8:
                    return "next"

            hint = label.hint or "Perform the sign."
            overlay.caption_box(frame, [hint], title="ISL hint", scale=0.6)
            overlay.text(
                frame, "SPACE skip   R redo   Q quit", 16, frame.shape[0] - 4, 0.45,
                overlay.MUTED,
            )

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ESC):
                return "quit"
            if key == ord(" "):
                self.result.skipped.append(name)
                return "next"
            if key == ord("r"):
                self._undo_attempt(name, dynamic, attempt_base)
                collected = 0
                track = []
                phase, phase_started = ("ready", time.time())

        return "next"

    # -- storage ----------------------------------------------------------

    def _undo_attempt(self, name: str, dynamic: bool, attempt_base: int) -> int:
        """Remove every row stored for ``name`` since ``attempt_base``.

        A held-pose take stores two rows when mirror augmentation is on, so the
        number of *takes* is not the number of rows to remove.
        """
        rows = max(0, self.result.recorded.get(name, 0) - attempt_base)
        store = self.dynamic_store if dynamic else self.static_store
        removed = store.remove_last(name, rows)
        self.result.recorded[name] = max(0, self.result.recorded.get(name, 0) - removed)
        return removed

    def _store_static(self, name: str, observation) -> int:
        added = 0
        self.static_store.add(static_features(observation), name, "webcam")
        added += 1
        if self.mirror and observation.any:
            self.static_store.add(static_features(mirror_frame(observation)), name, "mirror")
            added += 1
        self.result.recorded[name] = self.result.recorded.get(name, 0) + added
        return 1  # one *take*, even though mirroring stored two rows

    def _store_dynamic(self, name: str, track: list[np.ndarray]) -> int:
        arr = np.stack(track)
        self.dynamic_store.add(
            sequence_features(arr, self.settings.sequence_keyframes), name, "webcam"
        )
        self.result.recorded[name] = self.result.recorded.get(name, 0) + 1
        return 1

    def _save(self) -> None:
        if self.static_store.dirty:
            self.static_store.save(STATIC_STORE)
        if self.dynamic_store.dirty:
            self.dynamic_store.save(DYNAMIC_STORE)


def enroll(labels: list[str], **kwargs) -> EnrollResult:
    return EnrollmentSession(labels, **kwargs).run()

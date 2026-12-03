"""Regression tests for the command-line enrollment wizard.

The wizard normally needs a webcam and an OpenCV window; here a scripted
capture/landmarker and no-op window calls drive the real ``_capture_label``.
"""

from __future__ import annotations

import cv2
import numpy as np

from conftest import pose_frame
from isl.config import Settings
from isl.dataset import SampleStore
from isl.enroll import EnrollmentSession
from isl.features import FEATURE_DIM, sequence_dim


class _Capture:
    def read(self):
        return True, np.zeros((90, 160, 3), dtype=np.uint8)


class _Landmarker:
    def __init__(self):
        self.stamps = []
        self.n = 0

    def detect(self, frame, timestamp_ms=0):
        self.n += 1
        self.stamps.append(int(timestamp_ms))
        return pose_frame("OPEN", seed=self.n)


class _NoWindow:
    """Silences cv2's window calls and feeds scripted key presses."""

    def __init__(self, keys=None):
        self.keys = dict(keys or {})
        self.calls = 0

    def __enter__(self):
        self._imshow, self._wait = cv2.imshow, cv2.waitKey
        cv2.imshow = lambda *a, **k: None

        def wait(_delay=1):
            self.calls += 1
            return self.keys.get(self.calls, 255)

        cv2.waitKey = wait
        return self

    def __exit__(self, *exc):
        cv2.imshow, cv2.waitKey = self._imshow, self._wait


def _session(labels, **kw):
    settings = Settings()
    session = EnrollmentSession(labels, settings=settings, countdown_s=0.0, **kw)
    # never touch whatever is in the real data folder
    session.static_store = SampleStore(FEATURE_DIM, "static")
    session.dynamic_store = SampleStore(sequence_dim(settings.sequence_keyframes), "dynamic")
    return session


def test_timestamps_keep_increasing_from_one_sign_to_the_next():
    """Regression: a per-sign clock restarted near zero, so MediaPipe raised
    'Input timestamp must be monotonically increasing' on the second sign."""
    session = _session(["A", "B"], samples=3, mirror=False)
    landmarker = _Landmarker()
    with _NoWindow():
        assert session._capture_label(_Capture(), landmarker, "w", "A", 0) == "next"
        assert session._capture_label(_Capture(), landmarker, "w", "B", 1) == "next"
    assert session.static_store.count("A") == 3 and session.static_store.count("B") == 3
    assert all(b > a for a, b in zip(landmarker.stamps, landmarker.stamps[1:]))


def test_undo_attempt_removes_mirror_copies_but_keeps_earlier_samples():
    session = _session(["A"], samples=5, mirror=True)
    obs = pose_frame("OPEN")
    session.static_store.add(np.zeros(FEATURE_DIM, np.float32), "A", "earlier")
    session.result.recorded["A"] = 1
    for _ in range(3):
        session._store_static("A", obs)            # 3 takes -> 6 rows
    assert session.static_store.count("A") == 7
    assert session._undo_attempt("A", False, attempt_base=1) == 6
    assert session.static_store.count("A") == 1
    assert session.result.recorded["A"] == 1


def test_pressing_redo_leaves_exactly_one_clean_attempt():
    """Regression: redo used to remove one row per take, leaving the mirror copies behind."""
    session = _session(["A"], samples=3, mirror=True)
    # the 4th key poll is right after the first attempt's third take
    with _NoWindow(keys={4: ord("r")}):
        assert session._capture_label(_Capture(), _Landmarker(), "w", "A", 0) == "next"
    assert session.static_store.count("A") == 6        # 3 takes + 3 mirrors, nothing left over
    assert session.result.recorded["A"] == 6


def test_skip_and_quit_keys():
    session = _session(["A", "B"], samples=50, mirror=False)
    with _NoWindow(keys={3: ord(" ")}):
        assert session._capture_label(_Capture(), _Landmarker(), "w", "A", 0) == "next"
    assert session.result.skipped == ["A"]
    with _NoWindow(keys={2: ord("q")}):
        assert session._capture_label(_Capture(), _Landmarker(), "w", "B", 1) == "quit"


def test_monotonic_clock_never_repeats_even_when_called_in_a_tight_loop():
    from isl.landmarks import MonotonicClock

    clock = MonotonicClock()
    stamps = [clock.now_ms() for _ in range(5000)]
    assert stamps[0] >= 1
    assert all(b > a for a, b in zip(stamps, stamps[1:]))

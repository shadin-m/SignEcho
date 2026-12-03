"""Hand landmark extraction.

Wraps MediaPipe behind a small interface so the rest of the project never
touches MediaPipe directly. Two backends are supported and chosen
automatically:

``tasks``   the modern ``mediapipe.tasks`` HandLandmarker. Needs a
            ``hand_landmarker.task`` bundle on disk (``python -m isl doctor
            --fetch-model`` downloads it).
``legacy``  ``mediapipe.solutions.hands``. Ships its model inside the wheel,
            so it needs no download, but is deprecated upstream.

Both produce the same 21-point topology. Coordinates are **aspect corrected**:
MediaPipe normalises x and y independently to [0, 1], which squashes distances
on non-square frames. We rescale x by the frame aspect ratio so that a
distance in feature space means the same thing horizontally and vertically.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import HAND_TASK_FILE, HAND_TASK_URL, SETTINGS, Settings

NUM_LANDMARKS = 21

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGER_MCPS = (THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class LandmarkBackendError(RuntimeError):
    """Raised when no usable MediaPipe backend can be constructed."""


class MonotonicClock:
    """Millisecond timestamps that strictly increase, however fast frames arrive.

    MediaPipe's VIDEO mode raises ``ValueError: Input timestamp must be
    monotonically increasing`` for a repeated or backwards timestamp. Plain
    ``int(elapsed * 1000)`` repeats whenever two frames are handled within one
    millisecond, and a clock restarted per sign goes backwards, so every
    capture loop takes its timestamps from one of these.
    """

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._last = 0

    def now_ms(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000) + 1
        if ts <= self._last:
            ts = self._last + 1
        self._last = ts
        return ts


@dataclass
class HandObservation:
    """One detected hand in one frame."""

    points: np.ndarray  # (21, 3) float32, aspect corrected, x/y in frame units
    handedness: str  # "Left" or "Right", from the signer's own point of view
    score: float

    @property
    def wrist(self) -> np.ndarray:
        return self.points[WRIST]

    @property
    def scale(self) -> float:
        """Hand size: furthest landmark from the wrist. Never zero."""
        d = np.linalg.norm(self.points[:, :2] - self.points[WRIST, :2], axis=1)
        return float(max(d.max(), 1e-6))


@dataclass
class FrameObservation:
    """All hands detected in one frame, sorted into stable slots."""

    right: HandObservation | None
    left: HandObservation | None
    timestamp: float = 0.0
    aspect: float = 1.0

    @property
    def hands(self) -> list[HandObservation]:
        return [h for h in (self.right, self.left) if h is not None]

    @property
    def count(self) -> int:
        return len(self.hands)

    @property
    def any(self) -> bool:
        return self.count > 0

    @staticmethod
    def empty(timestamp: float = 0.0, aspect: float = 1.0) -> "FrameObservation":
        return FrameObservation(None, None, timestamp, aspect)


def _sort_into_slots(obs: Sequence[HandObservation]) -> tuple[HandObservation | None, HandObservation | None]:
    """Put observations into fixed (right, left) slots.

    Fixed slots matter: a two-handed ISL sign is only consistent if the same
    physical hand lands in the same part of the feature vector every frame.
    """
    right = left = None
    for hand in obs:
        if hand.handedness == "Right" and (right is None or hand.score > right.score):
            right = hand
        elif hand.handedness == "Left" and (left is None or hand.score > left.score):
            left = hand
    # If MediaPipe gave two hands the same label, keep the stronger one where it
    # is and move the other to the empty slot so we never drop a hand.
    leftovers = [h for h in obs if h is not right and h is not left]
    for hand in leftovers:
        if right is None:
            right = hand
        elif left is None:
            left = hand
    return right, left


def _to_array(landmark_list, aspect: float) -> np.ndarray:
    pts = np.empty((NUM_LANDMARKS, 3), dtype=np.float32)
    for i, lm in enumerate(landmark_list):
        pts[i, 0] = lm.x * aspect
        pts[i, 1] = lm.y
        pts[i, 2] = lm.z * aspect
    return pts


class HandLandmarker:
    """Frame -> :class:`FrameObservation`.

    Parameters
    ----------
    settings:
        Runtime configuration.
    static:
        ``True`` for independent images (ingestion), ``False`` for video where
        tracking across frames is cheaper and steadier.
    backend:
        ``"auto"``, ``"tasks"`` or ``"legacy"``.
    preview_is_mirrored:
        Set this when you hand in an already-flipped selfie frame. MediaPipe
        labels handedness from the image's point of view, so a mirrored frame
        reports the signer's right hand as "Left"; we swap it back.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        static: bool = False,
        backend: str = "auto",
        preview_is_mirrored: bool = False,
    ) -> None:
        self.settings = settings or SETTINGS
        self.static = static
        self.preview_is_mirrored = preview_is_mirrored
        self._impl = None
        self._kind = ""
        self._closed = False
        self._build(backend)

    # -- construction -----------------------------------------------------

    def _build(self, backend: str) -> None:
        errors: list[str] = []
        order: list[str]
        if backend == "auto":
            order = ["tasks", "legacy"] if Path(HAND_TASK_FILE).exists() else ["legacy", "tasks"]
        else:
            order = [backend]

        for name in order:
            try:
                if name == "tasks":
                    self._build_tasks()
                else:
                    self._build_legacy()
                self._kind = name
                return
            except Exception as exc:  # noqa: BLE001 - we report every attempt
                errors.append(f"  {name}: {type(exc).__name__}: {exc}")

        raise LandmarkBackendError(
            "Could not start a MediaPipe hand backend.\n"
            + "\n".join(errors)
            + "\n\n"
            "This is expected on a current `pip install mediapipe`: Google removed the "
            "bundled legacy Hands model from the wheel in 0.10.31 (mediapipe.solutions no "
            "longer exists there), so the Tasks API model has to be fetched once.\n\n"
            "Fix:\n"
            "  python -m isl doctor --fetch-model\n"
            f"  (needs network access; or download {HAND_TASK_URL}\n"
            f"   yourself and save it as {HAND_TASK_FILE})\n\n"
            "If you have no network access at all and happen to be on an old mediapipe\n"
            "pin (<=0.10.9) that still ships mediapipe.solutions, that also works, but\n"
            "it is unmaintained upstream and not guaranteed to have a wheel for your\n"
            "platform or Python version - the model fetch above is the supported path."
        )

    def _build_tasks(self) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not Path(HAND_TASK_FILE).exists():
            raise FileNotFoundError(f"{HAND_TASK_FILE} not found")

        base = mp_python.BaseOptions(model_asset_path=str(HAND_TASK_FILE))
        mode = vision.RunningMode.IMAGE if self.static else vision.RunningMode.VIDEO
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=mode,
            num_hands=self.settings.max_hands,
            min_hand_detection_confidence=self.settings.min_detection_confidence,
            min_hand_presence_confidence=self.settings.min_presence_confidence,
            min_tracking_confidence=self.settings.min_tracking_confidence,
        )
        self._impl = vision.HandLandmarker.create_from_options(options)

    def _build_legacy(self) -> None:
        import mediapipe as mp

        solutions = getattr(mp, "solutions", None)
        if solutions is None or not hasattr(solutions, "hands"):
            raise ImportError(
                "this mediapipe build has no mediapipe.solutions (tasks-only wheel)"
            )
        self._impl = solutions.hands.Hands(
            static_image_mode=self.static,
            max_num_hands=self.settings.max_hands,
            model_complexity=1,
            min_detection_confidence=self.settings.min_detection_confidence,
            min_tracking_confidence=self.settings.min_tracking_confidence,
        )

    # -- detection --------------------------------------------------------

    @property
    def backend(self) -> str:
        return self._kind

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int = 0) -> FrameObservation:
        """Detect hands in a BGR frame (the format OpenCV gives you)."""
        if self._closed:
            raise RuntimeError("HandLandmarker has been closed")
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameObservation.empty(timestamp_ms / 1000.0)

        height, width = frame_bgr.shape[:2]
        aspect = width / height if height else 1.0
        rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB without importing cv2 here

        if self._kind == "tasks":
            obs = self._detect_tasks(rgb, aspect, timestamp_ms)
        else:
            obs = self._detect_legacy(rgb, aspect)

        right, left = _sort_into_slots(obs)
        return FrameObservation(right, left, timestamp_ms / 1000.0, aspect)

    def _flip_label(self, label: str) -> str:
        if not self.preview_is_mirrored:
            return label
        return "Left" if label == "Right" else "Right"

    def _detect_tasks(self, rgb: np.ndarray, aspect: float, timestamp_ms: int) -> list[HandObservation]:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.static:
            result = self._impl.detect(image)
        else:
            result = self._impl.detect_for_video(image, int(timestamp_ms))

        out: list[HandObservation] = []
        for idx, hand in enumerate(result.hand_landmarks or []):
            cat = result.handedness[idx][0] if result.handedness else None
            label = self._flip_label(cat.category_name if cat else "Right")
            score = float(cat.score) if cat else 1.0
            out.append(HandObservation(_to_array(hand, aspect), label, score))
        return out

    def _detect_legacy(self, rgb: np.ndarray, aspect: float) -> list[HandObservation]:
        result = self._impl.process(np.ascontiguousarray(rgb))
        if not result.multi_hand_landmarks:
            return []
        out: list[HandObservation] = []
        handed = result.multi_handedness or []
        for idx, hand in enumerate(result.multi_hand_landmarks):
            if idx < len(handed) and handed[idx].classification:
                cls = handed[idx].classification[0]
                label = self._flip_label(cls.label)
                score = float(cls.score)
            else:
                label, score = "Right", 1.0
            out.append(HandObservation(_to_array(hand.landmark, aspect), label, score))
        return out

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if hasattr(self._impl, "close"):
                self._impl.close()
        except Exception:  # pragma: no cover - best effort teardown
            pass

    def __enter__(self) -> "HandLandmarker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def fetch_task_model(dest: Path | None = None) -> Path:
    """Download the HandLandmarker bundle. Needs network access."""
    import urllib.request

    dest = Path(dest or HAND_TASK_FILE)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(HAND_TASK_URL, timeout=60) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 16):
            fh.write(chunk)
    tmp.replace(dest)
    return dest

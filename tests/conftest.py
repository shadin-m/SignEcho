"""Shared fixtures.

The test suite never needs a camera or MediaPipe. It synthesises plausible
21-point hands directly, which makes every test deterministic and fast, and
means CI can verify the maths even on a headless box.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isl.landmarks import FrameObservation, HandObservation  # noqa: E402

# A relaxed open hand in MediaPipe's coordinate convention: wrist at the
# bottom, fingers fanning upward, values roughly in [0, 1].
_BASE = np.array(
    [
        [0.50, 0.90, 0.000],  # 0  wrist
        [0.42, 0.86, -0.005],  # 1  thumb cmc
        [0.36, 0.79, -0.010],  # 2  thumb mcp
        [0.32, 0.72, -0.015],  # 3  thumb ip
        [0.29, 0.66, -0.020],  # 4  thumb tip
        [0.45, 0.66, 0.000],  # 5  index mcp
        [0.44, 0.56, -0.005],  # 6
        [0.43, 0.50, -0.010],  # 7
        [0.43, 0.44, -0.015],  # 8  index tip
        [0.51, 0.65, 0.000],  # 9  middle mcp
        [0.51, 0.54, -0.005],  # 10
        [0.51, 0.47, -0.010],  # 11
        [0.51, 0.41, -0.015],  # 12 middle tip
        [0.57, 0.66, 0.000],  # 13 ring mcp
        [0.58, 0.56, -0.005],  # 14
        [0.58, 0.50, -0.010],  # 15
        [0.59, 0.45, -0.015],  # 16 ring tip
        [0.62, 0.69, 0.000],  # 17 pinky mcp
        [0.64, 0.61, -0.005],  # 18
        [0.65, 0.56, -0.010],  # 19
        [0.66, 0.52, -0.015],  # 20 pinky tip
    ],
    dtype=np.float32,
)

_FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def make_hand(
    *,
    curl: dict[str, float] | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    rotation: float = 0.0,
    handedness: str = "Right",
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> HandObservation:
    """Build a synthetic hand.

    ``curl`` maps a finger name to 0 (straight) .. 1 (folded into the palm),
    which is enough to make visually distinct, linearly separable poses.
    """
    pts = _BASE.copy()
    wrist = pts[0, :2].copy()

    for finger, amount in (curl or {}).items():
        for idx in _FINGER_CHAINS[finger]:
            pts[idx, :2] = pts[idx, :2] + (wrist - pts[idx, :2]) * float(amount)

    pts[:, :2] = (pts[:, :2] - wrist) * scale
    # MediaPipe reports z in roughly the same units as x, so a hand that is
    # closer to the camera has proportionally larger depth values too.
    pts[:, 2] = (pts[:, 2] - pts[0, 2]) * scale + pts[0, 2]
    if rotation:
        c, s = np.cos(rotation), np.sin(rotation)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts[:, :2] = pts[:, :2] @ rot.T
    pts[:, :2] += wrist + np.asarray(offset, dtype=np.float32)

    if noise:
        rng = rng or np.random.default_rng(0)
        pts[:, :2] += rng.normal(0.0, noise, size=pts[:, :2].shape).astype(np.float32)

    return HandObservation(pts.astype(np.float32), handedness, 0.99)


def make_frame(
    right: HandObservation | None = None,
    left: HandObservation | None = None,
    aspect: float = 16 / 9,
    timestamp: float = 0.0,
) -> FrameObservation:
    return FrameObservation(right=right, left=left, timestamp=timestamp, aspect=aspect)


# Five poses that are clearly different from one another, standing in for
# distinct signs.
POSE_RECIPES: dict[str, dict[str, float]] = {
    "OPEN": {},
    "FIST": {"thumb": 0.8, "index": 0.9, "middle": 0.9, "ring": 0.9, "pinky": 0.9},
    "POINT": {"thumb": 0.7, "middle": 0.9, "ring": 0.9, "pinky": 0.9},
    "PEACE": {"thumb": 0.7, "ring": 0.9, "pinky": 0.9},
    "PINKY": {"thumb": 0.7, "index": 0.9, "middle": 0.9, "ring": 0.9},
}


def pose_frame(name: str, seed: int = 0, two_handed: bool = False) -> FrameObservation:
    """A noisy, slightly varied instance of one of the recipe poses."""
    local = np.random.default_rng(seed)
    curl = POSE_RECIPES[name]
    right = make_hand(
        curl=curl,
        offset=(float(local.normal(0, 0.03)), float(local.normal(0, 0.03))),
        scale=float(1.0 + local.normal(0, 0.06)),
        rotation=float(local.normal(0, 0.05)),
        handedness="Right",
        noise=0.004,
        rng=local,
    )
    left = None
    if two_handed:
        left = make_hand(
            curl=curl,
            offset=(-0.25 + float(local.normal(0, 0.03)), float(local.normal(0, 0.03))),
            scale=float(1.0 + local.normal(0, 0.06)),
            handedness="Left",
            noise=0.004,
            rng=local,
        )
    return make_frame(right, left)


def pose_track(name: str, frames: int = 24, drift: float = 0.0, seed: int = 0):
    """A sequence of motion descriptors, optionally drifting sideways."""
    from isl.features import motion_features

    local = np.random.default_rng(seed)
    rows = []
    for i in range(frames):
        hand = make_hand(
            curl=POSE_RECIPES[name],
            offset=(drift * i, 0.0),
            noise=0.002,
            rng=local,
        )
        rows.append(motion_features(make_frame(hand)))
    return np.stack(rows)

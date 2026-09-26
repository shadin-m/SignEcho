"""Turning landmarks into vectors a classifier can learn from.

Two descriptors live here.

**Static** (:func:`static_features`) describes a single held pose. It is
invariant to where in the frame the sign happens, how far the signer is from
the camera, and the frame's aspect ratio, because none of those carry meaning.
It keeps orientation, because ISL letters genuinely differ by orientation.

**Sequence** (:func:`sequence_features`) describes a movement. It resamples a
buffer of frames to a fixed number of keyframes and keeps both the path shape
and its velocities. Wrist trajectories are mean-centred so the same wave made
on the left or right of frame looks the same.

Both return ``float32`` arrays of a fixed width; the widths are asserted in the
test suite so a refactor can never silently change the feature layout under a
trained model.
"""

from __future__ import annotations

import numpy as np

from .landmarks import (
    FINGERTIPS,
    FINGER_MCPS,
    INDEX_TIP,
    MIDDLE_TIP,
    NUM_LANDMARKS,
    PINKY_TIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
    FrameObservation,
    HandObservation,
)

# ---------------------------------------------------------------------------
# Layout constants (a trained model is only valid for one layout)
# ---------------------------------------------------------------------------

FEATURE_VERSION = 2

_COORDS = NUM_LANDMARKS * 3          # 63 normalised landmark coordinates
_TIP_TO_WRIST = 5                    # spread of each fingertip from the wrist
_THUMB_TO_TIPS = 4                   # thumb tip to the four other tips
_ADJACENT_TIPS = 3                   # index-middle, middle-ring, ring-pinky
_CURL = 5                            # tip-to-knuckle distance per finger
_PRESENCE = 1

PER_HAND_DIM = _COORDS + _TIP_TO_WRIST + _THUMB_TO_TIPS + _ADJACENT_TIPS + _CURL + _PRESENCE
GLOBAL_DIM = 6                       # inter-hand geometry
FEATURE_DIM = PER_HAND_DIM * 2 + GLOBAL_DIM

MOTION_PER_HAND = 14                 # wrist xy, scale, 5 tips xy, presence
MOTION_GLOBAL = 3                    # inter-wrist xy + distance
MOTION_DIM = MOTION_PER_HAND * 2 + MOTION_GLOBAL

_ADJACENT_PAIRS = ((INDEX_TIP, MIDDLE_TIP), (MIDDLE_TIP, RING_TIP), (RING_TIP, PINKY_TIP))
_THUMB_PAIRS = ((THUMB_TIP, INDEX_TIP), (THUMB_TIP, MIDDLE_TIP), (THUMB_TIP, RING_TIP), (THUMB_TIP, PINKY_TIP))


def sequence_dim(keyframes: int) -> int:
    """Width of a sequence vector for ``keyframes`` resampled frames."""
    return keyframes * MOTION_DIM + (keyframes - 1) * MOTION_DIM + 2


# ---------------------------------------------------------------------------
# Static descriptor
# ---------------------------------------------------------------------------


def _hand_block(hand: HandObservation | None) -> np.ndarray:
    out = np.zeros(PER_HAND_DIM, dtype=np.float32)
    if hand is None:
        return out

    pts = hand.points
    scale = hand.scale
    centred = (pts - pts[WRIST]) / scale

    cursor = 0
    out[cursor:cursor + _COORDS] = centred.reshape(-1)
    cursor += _COORDS

    tips = centred[list(FINGERTIPS), :2]
    out[cursor:cursor + _TIP_TO_WRIST] = np.linalg.norm(tips, axis=1)
    cursor += _TIP_TO_WRIST

    for a, b in _THUMB_PAIRS:
        out[cursor] = float(np.linalg.norm(centred[a, :2] - centred[b, :2]))
        cursor += 1

    for a, b in _ADJACENT_PAIRS:
        out[cursor] = float(np.linalg.norm(centred[a, :2] - centred[b, :2]))
        cursor += 1

    for tip, mcp in zip(FINGERTIPS, FINGER_MCPS):
        out[cursor] = float(np.linalg.norm(centred[tip, :2] - centred[mcp, :2]))
        cursor += 1

    out[cursor] = 1.0  # presence
    cursor += 1

    assert cursor == PER_HAND_DIM, f"hand block width drifted: {cursor} != {PER_HAND_DIM}"
    return out


def _global_block(frame: FrameObservation) -> np.ndarray:
    out = np.zeros(GLOBAL_DIM, dtype=np.float32)
    right, left = frame.right, frame.left
    if right is None or left is None:
        return out

    mean_scale = max((right.scale + left.scale) * 0.5, 1e-6)
    delta = (right.wrist - left.wrist) / mean_scale
    out[0:3] = delta
    out[3] = float(np.linalg.norm(delta[:2]))
    out[4] = float(np.log(max(right.scale, 1e-6) / max(left.scale, 1e-6)))
    out[5] = 1.0
    return out


def static_features(frame: FrameObservation) -> np.ndarray:
    """Fixed-width descriptor of one frame's hand pose."""
    return np.concatenate(
        [_hand_block(frame.right), _hand_block(frame.left), _global_block(frame)]
    ).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Motion descriptor
# ---------------------------------------------------------------------------


def _motion_hand_block(hand: HandObservation | None) -> np.ndarray:
    out = np.zeros(MOTION_PER_HAND, dtype=np.float32)
    if hand is None:
        return out
    scale = hand.scale
    out[0:2] = hand.wrist[:2]
    out[2] = scale
    tips = (hand.points[list(FINGERTIPS), :2] - hand.wrist[:2]) / scale
    out[3:13] = tips.reshape(-1)
    out[13] = 1.0
    return out


def motion_features(frame: FrameObservation) -> np.ndarray:
    """Per-frame descriptor used to build sequences."""
    out = np.zeros(MOTION_DIM, dtype=np.float32)
    out[0:MOTION_PER_HAND] = _motion_hand_block(frame.right)
    out[MOTION_PER_HAND:MOTION_PER_HAND * 2] = _motion_hand_block(frame.left)
    if frame.right is not None and frame.left is not None:
        delta = frame.right.wrist[:2] - frame.left.wrist[:2]
        out[MOTION_PER_HAND * 2:MOTION_PER_HAND * 2 + 2] = delta
        out[MOTION_PER_HAND * 2 + 2] = float(np.linalg.norm(delta))
    return out


def resample(track: np.ndarray, keyframes: int) -> np.ndarray:
    """Linearly resample a (T, D) track to exactly ``keyframes`` rows."""
    track = np.asarray(track, dtype=np.float32)
    if track.ndim != 2:
        raise ValueError(f"expected a 2-D track, got shape {track.shape}")
    length = track.shape[0]
    if length == 0:
        return np.zeros((keyframes, track.shape[1]), dtype=np.float32)
    if length == 1:
        return np.repeat(track, keyframes, axis=0)
    src = np.linspace(0.0, length - 1.0, num=length)
    dst = np.linspace(0.0, length - 1.0, num=keyframes)
    out = np.empty((keyframes, track.shape[1]), dtype=np.float32)
    for col in range(track.shape[1]):
        out[:, col] = np.interp(dst, src, track[:, col])
    return out


def sequence_features(track: np.ndarray, keyframes: int = 8) -> np.ndarray:
    """Fixed-width descriptor of a movement.

    ``track`` is a (T, MOTION_DIM) array of per-frame motion descriptors.
    """
    track = np.asarray(track, dtype=np.float32)
    if track.ndim != 2 or track.shape[1] != MOTION_DIM:
        raise ValueError(f"expected (T, {MOTION_DIM}) track, got {track.shape}")

    keys = resample(track, keyframes).copy()

    # Mean-centre each wrist trajectory: the path's shape is the signal, its
    # absolute position in frame is not.
    for base in (0, MOTION_PER_HAND):
        present = keys[:, base + 13] > 0.5
        if present.any():
            keys[present, base:base + 2] -= keys[present, base:base + 2].mean(axis=0)

    deltas = np.diff(keys, axis=0)
    path = np.zeros(2, dtype=np.float32)
    for i, base in enumerate((0, MOTION_PER_HAND)):
        path[i] = float(np.abs(np.diff(keys[:, base:base + 2], axis=0)).sum())

    return np.concatenate([keys.reshape(-1), deltas.reshape(-1), path]).astype(np.float32)


def motion_energy(track: np.ndarray) -> float:
    """Mean per-frame wrist displacement. Used to route static vs dynamic."""
    track = np.asarray(track, dtype=np.float32)
    if track.ndim != 2 or track.shape[0] < 2:
        return 0.0
    total, hands = 0.0, 0
    for base in (0, MOTION_PER_HAND):
        present = track[:, base + 13] > 0.5
        if present.sum() < 2:
            continue
        xy = track[present, base:base + 2]
        total += float(np.linalg.norm(np.diff(xy, axis=0), axis=1).mean())
        hands += 1
    return total / hands if hands else 0.0


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------


def mirror_hand(hand: HandObservation | None, aspect: float) -> HandObservation | None:
    """Reflect a hand across the vertical centre line of the frame."""
    if hand is None:
        return None
    pts = hand.points.copy()
    pts[:, 0] = aspect - pts[:, 0]
    flipped = "Left" if hand.handedness == "Right" else "Right"
    return HandObservation(pts, flipped, hand.score)


def mirror_frame(frame: FrameObservation) -> FrameObservation:
    """Left-handed version of a frame.

    A left-dominant signer produces the mirror image of a right-dominant one.
    Training on both doubles the data and makes the recogniser handedness
    agnostic, which matters a lot for a two-handed alphabet.
    """
    aspect = frame.aspect
    return FrameObservation(
        right=mirror_hand(frame.left, aspect),
        left=mirror_hand(frame.right, aspect),
        timestamp=frame.timestamp,
        aspect=aspect,
    )


def jitter(vector: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise, standing in for landmark estimation wobble."""
    noisy = vector + rng.normal(0.0, sigma, size=vector.shape).astype(np.float32)
    return noisy.astype(np.float32, copy=False)

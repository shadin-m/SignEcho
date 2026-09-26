"""Feature extraction: layout stability and the invariances we claim."""

from __future__ import annotations

import numpy as np


from _compat import approx, raises
from conftest import POSE_RECIPES, make_frame, make_hand

from isl.features import (
    FEATURE_DIM,
    MOTION_DIM,
    PER_HAND_DIM,
    mirror_frame,
    motion_energy,
    motion_features,
    resample,
    sequence_dim,
    sequence_features,
    static_features,
)
from isl.landmarks import FrameObservation


def test_feature_width_is_fixed():
    empty = static_features(FrameObservation.empty())
    one = static_features(make_frame(make_hand()))
    two = static_features(make_frame(make_hand(), make_hand(handedness="Left")))
    assert empty.shape == (FEATURE_DIM,)
    assert one.shape == (FEATURE_DIM,)
    assert two.shape == (FEATURE_DIM,)
    assert FEATURE_DIM == PER_HAND_DIM * 2 + 6


def test_empty_frame_is_all_zeros():
    vector = static_features(FrameObservation.empty())
    assert np.count_nonzero(vector) == 0


def test_presence_flags_track_which_hands_are_visible():
    right_only = static_features(make_frame(make_hand()))
    assert right_only[PER_HAND_DIM - 1] == approx(1.0)
    assert right_only[PER_HAND_DIM * 2 - 1] == approx(0.0)

    both = static_features(make_frame(make_hand(), make_hand(handedness="Left")))
    assert both[PER_HAND_DIM - 1] == approx(1.0)
    assert both[PER_HAND_DIM * 2 - 1] == approx(1.0)
    assert both[-1] == approx(1.0)  # both-hands flag


def test_features_are_translation_invariant():
    base = static_features(make_frame(make_hand()))
    moved = static_features(make_frame(make_hand(offset=(0.2, -0.15))))
    np.testing.assert_allclose(base, moved, atol=1e-5)


def test_features_are_scale_invariant():
    base = static_features(make_frame(make_hand()))
    nearer = static_features(make_frame(make_hand(scale=1.7)))
    np.testing.assert_allclose(base, nearer, atol=1e-5)


def test_features_keep_orientation():
    """Rotation must change the vector - ISL letters differ by orientation."""
    base = static_features(make_frame(make_hand()))
    turned = static_features(make_frame(make_hand(rotation=0.9)))
    assert np.linalg.norm(base - turned) > 0.5


def test_different_poses_are_far_apart():

    vectors = {
        name: static_features(make_frame(make_hand(curl=curl)))
        for name, curl in POSE_RECIPES.items()
    }
    names = list(vectors)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert np.linalg.norm(vectors[a] - vectors[b]) > 0.2, f"{a} vs {b} too close"


def test_inter_hand_geometry_is_recorded():
    close = static_features(
        make_frame(make_hand(offset=(0.05, 0)), make_hand(offset=(-0.05, 0), handedness="Left"))
    )
    far = static_features(
        make_frame(make_hand(offset=(0.3, 0)), make_hand(offset=(-0.3, 0), handedness="Left"))
    )
    assert far[-3] > close[-3]  # normalised inter-wrist distance


class TestMirroring:
    def test_mirror_swaps_hand_slots(self):
        frame = make_frame(make_hand(), None)
        mirrored = mirror_frame(frame)
        assert frame.right is not None and frame.left is None
        assert mirrored.right is None and mirrored.left is not None
        assert mirrored.left.handedness == "Left"

    def test_mirror_is_its_own_inverse(self):
        frame = make_frame(make_hand(), make_hand(offset=(-0.25, 0), handedness="Left"))
        twice = mirror_frame(mirror_frame(frame))
        np.testing.assert_allclose(
            static_features(frame), static_features(twice), atol=1e-5
        )

    def test_mirror_changes_the_vector(self):
        frame = make_frame(make_hand(curl={"index": 0.0, "pinky": 0.9}))
        assert np.linalg.norm(
            static_features(frame) - static_features(mirror_frame(frame))
        ) > 0.1


class TestSequences:
    def test_resample_hits_the_requested_length(self):
        track = np.random.default_rng(0).normal(size=(13, MOTION_DIM)).astype(np.float32)
        assert resample(track, 8).shape == (8, MOTION_DIM)
        assert resample(track[:1], 8).shape == (8, MOTION_DIM)
        assert resample(track[:0], 8).shape == (8, MOTION_DIM)

    def test_resample_preserves_endpoints(self):
        track = np.linspace(0, 1, 10, dtype=np.float32)[:, None].repeat(MOTION_DIM, axis=1)
        out = resample(track, 5)
        np.testing.assert_allclose(out[0], track[0], atol=1e-6)
        np.testing.assert_allclose(out[-1], track[-1], atol=1e-6)

    def test_sequence_width_matches_declaration(self):
        for keyframes in (4, 8, 12):
            track = np.zeros((20, MOTION_DIM), dtype=np.float32)
            assert sequence_features(track, keyframes).shape == (sequence_dim(keyframes),)

    def test_sequence_rejects_wrong_width(self):
        with raises(ValueError):
            sequence_features(np.zeros((10, 3), dtype=np.float32), 8)

    def test_trajectory_is_position_invariant(self):
        """The same wave on the left and right of frame must look the same."""

        def wave(x_start: float) -> np.ndarray:
            rows = []
            for t in np.linspace(0, 1, 20):
                hand = make_hand(offset=(x_start + 0.2 * float(np.sin(t * 6.28)), 0.0))
                rows.append(motion_features(make_frame(hand)))
            return np.stack(rows)

        left_side = sequence_features(wave(-0.2), 8)
        right_side = sequence_features(wave(0.3), 8)
        np.testing.assert_allclose(left_side, right_side, atol=1e-4)

    def test_motion_energy_separates_still_from_moving(self):
        still = np.stack([motion_features(make_frame(make_hand())) for _ in range(20)])
        moving = np.stack(
            [
                motion_features(make_frame(make_hand(offset=(0.03 * i, 0.0))))
                for i in range(20)
            ]
        )
        assert motion_energy(still) < 1e-6
        assert motion_energy(moving) > motion_energy(still)
        assert motion_energy(np.zeros((1, MOTION_DIM), dtype=np.float32)) == 0.0

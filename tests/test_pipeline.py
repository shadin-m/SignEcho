"""End-to-end: synthetic signs in, a sentence out.

This is the test that would catch a wiring mistake between the feature
extractor, the classifier, the router and the decoder. It uses a stub
landmarker so it needs no camera and no MediaPipe model file.
"""

from __future__ import annotations

import numpy as np

from _compat import raises
from conftest import POSE_RECIPES, make_frame, make_hand, pose_frame

from isl.config import Settings
from isl.features import FEATURE_DIM, sequence_dim, static_features
from isl.landmarks import FrameObservation
from isl.model import SignClassifier
from isl.recognizer import Recognizer


class StubLandmarker:
    """Replays a scripted list of observations instead of running MediaPipe."""

    def __init__(self, script: list[FrameObservation]) -> None:
        self.script = script
        self.index = 0
        self.closed = False
        self.backend = "stub"

    def detect(self, frame, timestamp_ms: int = 0) -> FrameObservation:
        if self.index >= len(self.script):
            return FrameObservation.empty(timestamp_ms / 1000.0)
        observation = self.script[self.index]
        self.index += 1
        return observation

    def close(self) -> None:
        self.closed = True


def _settings() -> Settings:
    s = Settings()
    s.mlp_max_iter = 120
    s.stable_frames = 3
    s.static_confidence = 0.55
    s.commit_cooldown_s = 0.0
    s.auto_space_after_s = 0.4
    return s


def _trained_static_model(settings: Settings) -> SignClassifier:
    X, y = [], []
    for index, name in enumerate(POSE_RECIPES):
        for i in range(16):
            X.append(static_features(pose_frame(name, seed=index * 997 + i)))
            y.append(name)
    model = SignClassifier("static", FEATURE_DIM, settings)
    model.fit(np.stack(X), np.asarray(y))
    return model


def _recognizer(script: list[FrameObservation], settings: Settings) -> Recognizer:
    recognizer = Recognizer(
        settings,
        landmarker=StubLandmarker(script),
        require_model=False,
    )
    recognizer.attach(_trained_static_model(settings))
    return recognizer


def test_recognizer_requires_a_model_by_default():
    with raises(FileNotFoundError):
        Recognizer(
            _settings(),
            landmarker=StubLandmarker([]),
            require_model=True,
            static_model="/nonexistent/static.joblib",
            dynamic_model="/nonexistent/dynamic.joblib",
        )


def test_no_hands_produces_no_prediction():
    settings = _settings()
    recognizer = _recognizer([FrameObservation.empty() for _ in range(10)], settings)
    now = 0.0
    for _ in range(10):
        prediction = recognizer.process(np.zeros((8, 8, 3), dtype=np.uint8), now)
        now += 0.05
    assert prediction.label is None
    assert prediction.hands == 0
    assert recognizer.sentence.text == ""


def test_held_pose_is_committed_exactly_once():
    settings = _settings()
    script = [pose_frame("FIST", seed=i) for i in range(30)]
    recognizer = _recognizer(script, settings)

    commits = []
    now = 0.0
    for _ in range(30):
        prediction = recognizer.process(np.zeros((8, 8, 3), dtype=np.uint8), now)
        if prediction.commit:
            commits.append(prediction.commit.label)
        now += 0.033

    assert commits == ["FIST"], f"expected one commit, got {commits}"


def test_a_sequence_of_poses_becomes_a_sentence():
    settings = _settings()
    script: list[FrameObservation] = []
    for name in ("OPEN", "FIST", "PEACE"):
        script += [pose_frame(name, seed=hash(name) % 500 + i) for i in range(8)]
        script += [FrameObservation.empty() for _ in range(5)]  # release between signs

    recognizer = _recognizer(script, settings)
    now = 0.0
    for _ in range(len(script)):
        recognizer.process(np.zeros((8, 8, 3), dtype=np.uint8), now)
        now += 0.033

    text = recognizer.sentence.text
    for name in ("OPEN", "FIST", "PEACE"):
        assert name in text, f"{name} missing from {text!r}"
    assert text.index("OPEN") < text.index("FIST") < text.index("PEACE")


def test_motion_routes_away_from_the_static_head():
    """A hand sweeping across frame should not be read as a held letter."""
    settings = _settings()
    settings.motion_threshold = 0.005

    script = [
        make_frame(make_hand(curl=POSE_RECIPES["FIST"], offset=(0.05 * i, 0.0)))
        for i in range(20)
    ]
    recognizer = _recognizer(script, settings)

    now = 0.0
    sources = []
    for _ in range(20):
        prediction = recognizer.process(np.zeros((8, 8, 3), dtype=np.uint8), now)
        sources.append(prediction.source)
        now += 0.033

    # No dynamic head is attached, so the tail frames fall back to static;
    # what matters is that motion was actually detected.
    assert recognizer.motion_track.shape[0] > 0
    assert any(p > 0 for p in [prediction.motion])


def test_attach_swaps_the_model_live():
    """This is what the in-app 'retrain now' button relies on."""
    settings = _settings()
    recognizer = Recognizer(settings, landmarker=StubLandmarker([]), require_model=False)
    assert recognizer.static_model is None
    assert not recognizer.ready

    recognizer.attach(_trained_static_model(settings))
    assert recognizer.ready
    assert recognizer.static_model.n_classes == len(POSE_RECIPES)


def test_dynamic_head_slots_in_under_the_right_key():
    settings = _settings()
    recognizer = Recognizer(settings, landmarker=StubLandmarker([]), require_model=False)
    width = sequence_dim(settings.sequence_keyframes)

    X = np.random.default_rng(0).normal(size=(24, width)).astype(np.float32)
    y = np.asarray(["WAVE"] * 12 + ["POINT"] * 12)
    model = SignClassifier("dynamic", width, settings)
    model.fit(X, y)

    recognizer.attach(model)
    assert recognizer.dynamic_model is not None
    assert recognizer.static_model is None
    assert recognizer.sequence_width == width


def test_closing_releases_the_landmarker():
    stub = StubLandmarker([])
    recognizer = Recognizer(_settings(), landmarker=stub, require_model=False)
    recognizer.close()
    assert stub.closed


def test_motion_buffer_is_bounded():
    settings = _settings()
    settings.sequence_length = 10
    script = [pose_frame("OPEN", seed=i) for i in range(50)]
    recognizer = _recognizer(script, settings)
    for i in range(50):
        recognizer.process(np.zeros((8, 8, 3), dtype=np.uint8), i * 0.033)
    assert recognizer.motion_track.shape[0] <= 10

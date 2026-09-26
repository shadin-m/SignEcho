"""The classifier, including the properties the real-time training mode needs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from _compat import raises
from conftest import POSE_RECIPES, make_frame, make_hand, pose_frame

from isl.config import Settings
from isl.features import FEATURE_DIM, static_features
from isl.model import NotFittedError, SignClassifier


def _settings() -> Settings:
    s = Settings()
    s.mlp_max_iter = 120  # keep the suite fast
    return s


def _pose_dataset(per_class: int = 14, two_handed: bool = False):
    X, y = [], []
    for index, name in enumerate(POSE_RECIPES):
        for i in range(per_class):
            frame = pose_frame(name, seed=index * 1000 + i, two_handed=two_handed)
            X.append(static_features(frame))
            y.append(name)
    return np.stack(X), np.asarray(y)


def test_predicting_before_training_raises():
    model = SignClassifier("static", FEATURE_DIM, _settings())
    assert not model.fitted
    with raises(NotFittedError):
        model.predict(np.zeros(FEATURE_DIM, dtype=np.float32))


def test_learns_separable_poses():
    X, y = _pose_dataset()
    model = SignClassifier("static", FEATURE_DIM, _settings())
    report = model.fit(X, y)

    assert report.classes == len(POSE_RECIPES)
    assert report.used_mlp
    assert report.train_accuracy > 0.95
    assert model.n_classes == len(POSE_RECIPES)


def test_generalises_to_unseen_samples():
    X, y = _pose_dataset(per_class=16)
    model = SignClassifier("static", FEATURE_DIM, _settings())
    model.fit(X, y)

    held_out_X, held_out_y = [], []
    for index, name in enumerate(POSE_RECIPES):
        for i in range(6):
            frame = pose_frame(name, seed=500_000 + index * 77 + i)
            held_out_X.append(static_features(frame))
            held_out_y.append(name)

    predictions = model.predict_batch(np.stack(held_out_X))
    accuracy = float((predictions == np.asarray(held_out_y)).mean())
    assert accuracy > 0.85, f"holdout accuracy too low: {accuracy:.2%}"


def test_one_shot_learning_works_for_realtime_training():
    """A brand new sign with a single example must already be recognisable."""
    X, y = [], []
    for index, name in enumerate(["OPEN", "FIST"]):
        for i in range(10):
            X.append(static_features(pose_frame(name, seed=index * 31 + i)))
            y.append(name)
    # Exactly one example of the new sign.
    X.append(static_features(pose_frame("PINKY", seed=9001)))
    y.append("PINKY")

    model = SignClassifier("static", FEATURE_DIM, _settings())
    model.fit(np.stack(X), np.asarray(y))

    probe = static_features(pose_frame("PINKY", seed=9002))
    label, confidence = model.predict(probe)
    assert label == "PINKY"
    assert confidence > 0.4


def test_tiny_dataset_falls_back_to_knn_only():
    X, y = [], []
    for name in ("OPEN", "FIST"):
        for i in range(3):
            X.append(static_features(pose_frame(name, seed=i)))
            y.append(name)
    model = SignClassifier("static", FEATURE_DIM, _settings())
    report = model.fit(np.stack(X), np.asarray(y))
    assert not report.used_mlp
    assert any("kNN only" in note for note in report.notes)
    assert model.predict(X[0])[0] == "OPEN"


def test_probabilities_are_normalised_and_aligned():
    X, y = _pose_dataset(per_class=12)
    model = SignClassifier("static", FEATURE_DIM, _settings())
    model.fit(X, y)

    proba = model.predict_proba(X[0])
    assert proba.shape == (model.n_classes,)
    assert abs(float(proba.sum()) - 1.0) < 1e-6
    assert (proba >= 0).all()

    batch = model.predict_proba_batch(X[:5])
    assert batch.shape == (5, model.n_classes)
    np.testing.assert_allclose(batch.sum(axis=1), np.ones(5), atol=1e-6)


def test_top_k_is_ordered_and_bounded():
    X, y = _pose_dataset(per_class=12)
    model = SignClassifier("static", FEATURE_DIM, _settings())
    model.fit(X, y)

    top = model.top_k(X[0], 3)
    assert len(top) == 3
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)
    assert top[0][0] == y[0]


def test_two_handed_signs_are_learnable():
    X, y = _pose_dataset(per_class=14, two_handed=True)
    model = SignClassifier("static", FEATURE_DIM, _settings())
    report = model.fit(X, y)
    assert report.train_accuracy > 0.95


def test_one_and_two_handed_versions_are_distinguished():
    """A two-handed sign must not collapse onto its one-handed lookalike."""
    X, y = [], []
    for i in range(14):
        X.append(static_features(pose_frame("OPEN", seed=i, two_handed=False)))
        y.append("ONE_HANDED")
        X.append(static_features(pose_frame("OPEN", seed=i, two_handed=True)))
        y.append("TWO_HANDED")

    model = SignClassifier("static", FEATURE_DIM, _settings())
    model.fit(np.stack(X), np.asarray(y))

    assert model.predict(static_features(pose_frame("OPEN", seed=777, two_handed=True)))[0] == "TWO_HANDED"
    assert model.predict(static_features(pose_frame("OPEN", seed=778, two_handed=False)))[0] == "ONE_HANDED"


class TestValidation:
    def test_empty_dataset_is_rejected(self):
        model = SignClassifier("static", FEATURE_DIM, _settings())
        with raises(ValueError):
            model.fit(np.zeros((0, FEATURE_DIM), dtype=np.float32), np.asarray([]))

    def test_wrong_width_is_rejected(self):
        model = SignClassifier("static", FEATURE_DIM, _settings())
        with raises(ValueError):
            model.fit(np.zeros((4, 5), dtype=np.float32), np.asarray(["a"] * 4))

    def test_mismatched_lengths_are_rejected(self):
        model = SignClassifier("static", FEATURE_DIM, _settings())
        with raises(ValueError):
            model.fit(np.zeros((4, FEATURE_DIM), dtype=np.float32), np.asarray(["a"] * 3))

    def test_nan_in_training_data_is_rejected(self):
        X, y = _pose_dataset(per_class=4)
        X = X.copy()
        X[2, 5] = np.nan
        model = SignClassifier("static", FEATURE_DIM, _settings())
        with raises(ValueError):
            model.fit(X, y)

    def test_wrong_width_at_inference_is_rejected(self):
        X, y = _pose_dataset(per_class=12)
        model = SignClassifier("static", FEATURE_DIM, _settings())
        model.fit(X, y)
        with raises(ValueError):
            model.predict(np.zeros(FEATURE_DIM - 3, dtype=np.float32))


class TestPersistence:
    def test_round_trip_gives_identical_predictions(self):
        X, y = _pose_dataset(per_class=12)
        model = SignClassifier("static", FEATURE_DIM, _settings())
        model.fit(X, y)
        before = model.predict_proba_batch(X[:8])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.joblib"
            model.save(path)
            restored = SignClassifier.load(path, _settings())

        np.testing.assert_allclose(before, restored.predict_proba_batch(X[:8]), atol=1e-9)
        assert restored.labels == model.labels
        assert restored.kind == "static"

    def test_loading_a_missing_model_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with raises(FileNotFoundError):
                SignClassifier.load(Path(tmp) / "nope.joblib")

    def test_stale_feature_version_is_refused(self):
        import joblib

        X, y = _pose_dataset(per_class=12)
        model = SignClassifier("static", FEATURE_DIM, _settings())
        model.fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.joblib"
            model.save(path)
            payload = joblib.load(path)
            payload["feature_version"] = 0
            joblib.dump(payload, path)
            with raises(ValueError):
                SignClassifier.load(path)

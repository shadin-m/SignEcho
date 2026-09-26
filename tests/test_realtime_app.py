"""The live app - the one big module nothing else exercises by accident.

``LiveApp`` now accepts an injected landmarker and injected store/model paths
specifically so it can be built and driven here without a camera, a display,
or a real MediaPipe backend.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from conftest import POSE_RECIPES, pose_frame

from isl.config import Settings
from isl.decoder import BACKSPACE, CLEAR, SPACE
from isl.landmarks import FrameObservation
from isl.realtime import LiveApp

ORD = ord  # readability: ORD("t") reads better than ord("t") in a key-sequence list


class StubLandmarker:
    def __init__(self, script=None):
        self.script = script or []
        self.index = 0
        self.closed = False
        self.backend = "stub"

    def detect(self, frame, timestamp_ms: int = 0) -> FrameObservation:
        if not self.script:
            return FrameObservation.empty(timestamp_ms / 1000.0)
        observation = self.script[self.index % len(self.script)]
        self.index += 1
        return observation

    def close(self) -> None:
        self.closed = True


def _settings() -> Settings:
    s = Settings()
    s.mlp_max_iter = 100
    s.stable_frames = 3
    s.static_confidence = 0.55
    s.commit_cooldown_s = 0.0
    return s


def _app(tmp_path: Path, script=None, settings: Settings | None = None) -> LiveApp:
    return LiveApp(
        settings or _settings(),
        landmarker=StubLandmarker(script),
        static_store_path=tmp_path / "static.npz",
        dynamic_store_path=tmp_path / "dynamic.npz",
        static_model_path=tmp_path / "static.joblib",
        dynamic_model_path=tmp_path / "dynamic.joblib",
        export_dir=tmp_path / "exports",
    )


def test_starts_in_train_mode_when_nothing_is_trained_yet():
    with tempfile.TemporaryDirectory() as tmp:
        app = _app(Path(tmp))
    assert app.state.mode == "train"
    assert not app.recognizer.ready


def test_starts_in_recognise_mode_once_a_model_exists():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Train and save a tiny model first, exactly as `isl train` would.
        _train_and_save(tmp_path)
        app = _app(tmp_path)
    assert app.state.mode == "recognise"
    assert app.recognizer.ready


def _train_and_save(tmp_path: Path) -> None:
    from isl.dataset import SampleStore
    from isl.features import FEATURE_DIM, static_features
    from isl.model import SignClassifier

    store = SampleStore(FEATURE_DIM, "static")
    for i, name in enumerate(("OPEN", "FIST")):
        for j in range(10):
            store.add(static_features(pose_frame(name, seed=i * 50 + j)), name, "webcam")
    store.save(tmp_path / "static.npz")

    model = SignClassifier("static", FEATURE_DIM, _settings())
    X, y = store.arrays()
    model.fit(X, y)
    model.save(tmp_path / "static.joblib")


class TestRecogniseModeKeys:
    def test_space_backspace_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "recognise"
            sentence = app.recognizer.sentence

            sentence.text = "HI"
            app._handle_recognise_key(ORD(" "))
            assert sentence.text == "HI "
            app._handle_recognise_key(8)  # backspace
            assert sentence.text == "HI"
            app._handle_recognise_key(ORD("c"))
            assert sentence.text == ""

    def test_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            sentence = app.recognizer.sentence
            sentence.text = "AB"
            sentence._history.append("A")
            app._handle_recognise_key(ORD("u"))
            assert sentence.text == "A"

    def test_t_switches_to_train_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "recognise"
            app._handle_recognise_key(ORD("t"))
            assert app.state.mode == "train"

    def test_h_toggles_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            before = app.state.show_help
            app._handle_recognise_key(ORD("h"))
            assert app.state.show_help != before

    def test_q_and_escape_signal_quit(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            assert app._handle_recognise_key(ORD("q")) == "quit"
            assert app._handle_recognise_key(27) == "quit"

    def test_m_cycles_through_head_modes_and_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            assert app.state.head == "auto"
            app._handle_recognise_key(ORD("m"))
            assert app.state.head == "static"
            app._handle_recognise_key(ORD("m"))
            assert app.state.head == "dynamic"
            app._handle_recognise_key(ORD("m"))
            assert app.state.head == "auto"

    def test_export_writes_a_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = _app(tmp_path)
            app.recognizer.sentence.text = "hello world"
            app._export_transcript()

            written = list((tmp_path / "exports").glob("transcript_*.txt"))
            assert len(written) == 1
            assert written[0].read_text(encoding="utf-8").strip() == "hello world"
        assert "saved" in app.state.toast

    def test_export_with_nothing_to_save_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app._export_transcript()
        assert "nothing" in app.state.toast


class TestTrainModeFlow:
    def test_typing_builds_the_label_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            for ch in "hello":
                app._handle_train_key(ORD(ch))
            assert app._current_label == "HELLO"

    def test_backspace_edits_the_label_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.label_buffer = "HELLO"
            app._handle_train_key(8)
            assert app._current_label == "HELL"

    def test_recording_a_new_static_sign_end_to_end(self):
        """Type a name, record real frames, retrain, and use it - the exact
        flow the in-app train mode promises. Names are typed in lowercase,
        as a real keyboard would send them without Shift held."""
        script = [pose_frame("PEACE", seed=i) for i in range(60)] + \
                 [pose_frame("FIST", seed=1000 + i) for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp), script=script)
            app.state.mode = "train"

            for name, count in (("PEACE", 15), ("FIST", 15)):
                app.state.label_buffer = ""
                for ch in name.lower():
                    app._handle_train_key(ORD(ch))
                assert app._current_label == name, (
                    f"typing {name.lower()!r} produced {app._current_label!r} - "
                    "a letter was swallowed by a shortcut"
                )
                app.state.recording = True
                for _ in range(count):
                    observation = app.recognizer.observe(np.zeros((4, 4, 3), dtype=np.uint8))
                    app._record_frame(observation)
                app.state.recording = False

            assert app.static_store.count("PEACE") >= 15
            assert app.static_store.count("FIST") >= 15

            app._retrain()
            assert app.state.mode == "recognise"
            assert app.recognizer.static_model is not None
            assert "PEACE" in app.recognizer.static_model.labels
            assert "FIST" in app.recognizer.static_model.labels

    def test_every_letter_is_typeable_including_shortcut_letters(self):
        """r, t, h, k, d, q collided with train-mode shortcuts before they
        were made Shift-only. Confirm the full alphabet types correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            for ch in "abcdefghijklmnopqrstuvwxyz0123456789":
                app._handle_train_key(ORD(ch))
            assert app._current_label == "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def test_shortcut_letters_still_work_as_shift_uppercase(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            app.state.show_help = False  # a model-less app starts with this True
            assert app._handle_train_key(ORD("K")) is None
            assert app.state.train_kind == "dynamic"
            assert app._handle_train_key(ORD("H")) is None
            assert app.state.show_help is True
            assert app._handle_train_key(ORD("T")) is None
            assert app.state.mode == "recognise"

    def test_retrain_refuses_with_fewer_than_two_signs(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            app.state.label_buffer = "ONLYONE"
            for _ in range(20):
                observation = pose_frame("OPEN", seed=1)
                app._record_frame(observation)
            app._retrain()
            assert "need at least 2" in app.state.toast
            assert app.recognizer.static_model is None

    def test_recording_with_no_label_does_not_crash_and_pauses(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            app.state.recording = True
            app._record_frame(pose_frame("OPEN", seed=1))
            assert app.state.recording is False

    def test_delete_recent_removes_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.label_buffer = "OPEN"
            for i in range(20):
                app._record_frame(pose_frame("OPEN", seed=i))
            before = app.static_store.count("OPEN")
            app._delete_recent()
            after = app.static_store.count("OPEN")
            assert after == max(0, before - 10)

    def test_k_toggles_train_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            assert app.state.train_kind == "static"
            app._handle_train_key(ORD("K"))
            assert app.state.train_kind == "dynamic"
            app._handle_train_key(ORD("K"))
            assert app.state.train_kind == "static"

    def test_lowercase_k_types_instead_of_toggling(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app._handle_train_key(ORD("k"))
            assert app.state.train_kind == "static"  # unchanged
            assert app._current_label == "K"

    def test_t_returns_to_recognise_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            app.state.recording = True
            app._handle_train_key(ORD("T"))
            assert app.state.mode == "recognise"
            assert app.state.recording is False

    def test_lowercase_t_types_instead_of_switching_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            app._handle_train_key(ORD("t"))
            assert app.state.mode == "train"  # unchanged
            assert app._current_label == "T"

    def test_capital_q_quits_but_lowercase_q_is_typed_into_label(self):
        """In train mode, 'q' is a valid label character - only Q/Esc quit."""
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            assert app._handle_train_key(ORD("q")) is None
            assert app._current_label == "Q"
            assert app._handle_train_key(ORD("Q")) == "quit"


class TestPersistenceRoundTrip:
    def test_persist_writes_only_when_dirty(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = _app(tmp_path)
            app._persist()
            assert not (tmp_path / "static.npz").exists()

            app.static_store.add(
                np.zeros(app.static_store.feature_dim, dtype=np.float32), "A", "webcam"
            )
            app._persist()
            assert (tmp_path / "static.npz").exists()

    def test_saved_samples_survive_a_fresh_app_instance(self):
        settings = _settings()
        settings.augment_mirror = False  # isolate persistence from augmentation
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = _app(tmp_path, settings=settings)
            app.state.label_buffer = "OPEN"
            for i in range(5):
                app._record_frame(pose_frame("OPEN", seed=i))
            app._persist()

            reloaded = _app(tmp_path, settings=settings)
        assert reloaded.static_store.count("OPEN") == 5

    def test_live_recording_mirrors_by_default(self):
        """augment_mirror defaults to True, so each real-hand frame recorded
        live should also bank its mirrored (opposite-handed) copy."""
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))  # default settings: augment_mirror=True
            assert app.settings.augment_mirror
            app.state.label_buffer = "OPEN"
            for i in range(5):
                app._record_frame(pose_frame("OPEN", seed=i))
        assert app.static_store.count("OPEN") == 10
        assert app.static_store.stats().per_source.get("mirror") == 5


class TestDrawingDoesNotCrash:
    """overlay.py uses real cv2 drawing primitives (no display needed) - this
    exercises the whole HUD against a synthetic frame."""

    def test_recognise_hud_with_a_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _train_and_save(tmp_path)
            app = _app(tmp_path, script=[pose_frame("OPEN", seed=i) for i in range(10)])
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            for _ in range(5):
                observation = app.recognizer.observe(frame)
                app.recognizer.push_motion(observation)
                prediction = app.recognizer.classify(observation, 0.0)
                app._draw(frame, observation, prediction)
            assert frame.shape == (480, 640, 3)

    def test_train_hud_with_help_and_toast_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "train"
            app.state.show_help = True
            app.state.label_buffer = "HELLO"
            app.state.say("recording...", seconds=10.0)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            observation = pose_frame("OPEN", seed=0)
            app._draw(frame, observation, None)
            assert frame.shape == (480, 640, 3)

    def test_empty_prediction_top_list_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = _app(Path(tmp))
            app.state.mode = "recognise"
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            app._draw(frame, FrameObservation.empty(), None)
            assert frame.shape == (240, 320, 3)


def test_close_releases_the_landmarker():
    with tempfile.TemporaryDirectory() as tmp:
        app = _app(Path(tmp))
        landmarker = app.recognizer.landmarker
        app.recognizer.close()
    assert landmarker.closed

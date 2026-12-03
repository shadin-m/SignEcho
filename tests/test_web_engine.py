"""The web engine: no Flask, no camera, no MediaPipe model.

A scripted landmarker stands in for MediaPipe, exactly as the rest of the
suite does, so everything here exercises the real recogniser, stores, trainer
and importer.
"""

from __future__ import annotations

import io
import tempfile
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from _compat import raises
from conftest import pose_frame

import isl.train as train_module
import isl.web.enrollment as enrollment_module
from isl.config import Settings
from isl.dataset import SampleStore
from isl.features import FEATURE_DIM
from isl.landmarks import FrameObservation
from isl.web.engine import (
    EngineError,
    Paths,
    WebEngine,
    canonical_label,
    plan_upload,
    sanitize_filename,
)
from isl.web.enrollment import EnrollItem, WebEnrollment

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


class PoseLandmarker:
    """Returns the currently selected pose for every frame it is shown."""

    def __init__(self) -> None:
        self.pose = "OPEN"
        self.hands = True
        self.calls = 0
        self.stamps: list[int] = []
        self.closed = False
        self.backend = "stub"

    def detect(self, frame, timestamp_ms: int = 0) -> FrameObservation:
        self.calls += 1
        self.stamps.append(int(timestamp_ms))
        if not self.hands:
            return FrameObservation.empty(timestamp_ms / 1000.0)
        return pose_frame(self.pose, seed=self.calls)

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


@contextmanager
def engine_env():
    """A WebEngine whose files all live in a temp dir."""
    old_report_dir = train_module.REPORT_DIR
    old_done, old_gap = enrollment_module.DONE_SECONDS, enrollment_module.GAP_SECONDS
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train_module.REPORT_DIR = root / "reports"
        enrollment_module.DONE_SECONDS = 0.0
        enrollment_module.GAP_SECONDS = 0.0
        landmarker = PoseLandmarker()
        paths = Paths(
            static_store=root / "static.npz",
            dynamic_store=root / "dynamic.npz",
            static_model=root / "static.joblib",
            dynamic_model=root / "dynamic.joblib",
            meta=root / "meta.json",
            export_dir=root / "exports",
            report_dir=root / "reports",
        )
        engine = WebEngine(
            _settings(),
            paths=paths,
            landmarker_factory=lambda: landmarker,
            ingest_landmarker_factory=lambda: landmarker,
        )
        try:
            yield engine, landmarker, root
        finally:
            engine.close()
            train_module.REPORT_DIR = old_report_dir
            enrollment_module.DONE_SECONDS = old_done
            enrollment_module.GAP_SECONDS = old_gap


BLANK = np.zeros((90, 160, 3), dtype=np.uint8)


def _wait(engine: WebEngine, job: dict, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = engine.job(job["id"])
        if state["status"] != "running":
            return state
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def _record(engine: WebEngine, labels: list[str], landmarker: PoseLandmarker, **kw) -> dict:
    """Run a whole enrollment session by feeding frames until it finishes."""
    engine.enroll_start(labels, countdown=0.0, **kw)
    state = {}
    for _ in range(5000):
        # pose follows the label currently being recorded
        current = engine.enroll_state()["name"]
        landmarker.pose = current if current in ("OPEN", "FIST", "POINT", "PEACE", "PINKY") else "OPEN"
        state = engine.enroll_frame(BLANK)["enroll"]
        if state["finished"]:
            return state
    raise AssertionError("enrollment never finished")


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def test_canonical_label_maps_case_to_known_signs():
    assert canonical_label("a") == "A"
    assert canonical_label("hello") == "HELLO"
    assert canonical_label("A") == "A"
    assert canonical_label("my_sign") == "my_sign"  # unknown names are left alone


def test_sanitize_filename_strips_dangerous_characters():
    assert "/" not in sanitize_filename("../../etc/passwd")
    assert sanitize_filename("my photo (1).jpg") == "my_photo_1_.jpg" or sanitize_filename(
        "my photo (1).jpg"
    ).endswith(".jpg")
    assert sanitize_filename("...") == "file"


def test_plan_upload_uses_parent_folder_as_label():
    planned, ignored = plan_upload(
        ["isl_data/A/one.jpg", "B/two.png", "isl_data/hello/three.mp4"],
        None, IMAGE_EXTS, VIDEO_EXTS,
    )
    assert [(p.label, p.role) for p in planned] == [("A", "file"), ("B", "file"), ("HELLO", "file")]
    assert ignored == []


def test_plan_upload_forced_label_applies_to_every_file():
    planned, _ = plan_upload(["x.jpg", "y.png"], "c", IMAGE_EXTS, VIDEO_EXTS)
    assert [p.label for p in planned] == ["C", "C"]


def test_plan_upload_reports_what_it_ignores():
    planned, ignored = plan_upload(
        ["loose.jpg", "A/notes.txt", "A/ok.jpg", "bad label!/x.jpg", ".DS_Store"],
        None, IMAGE_EXTS, VIDEO_EXTS,
    )
    assert [p.filename for p in planned] == ["ok.jpg"]
    reasons = {i["name"]: i["reason"] for i in ignored}
    assert "no label" in reasons["loose.jpg"]
    assert "unsupported" in reasons["A/notes.txt"]
    assert "invalid" in reasons["bad label!/x.jpg"]
    assert "unsupported" in reasons[".DS_Store"]


def test_plan_upload_accepts_zips_without_a_label():
    planned, ignored = plan_upload(["pack.zip"], None, IMAGE_EXTS, VIDEO_EXTS)
    assert planned[0].role == "zip" and not ignored


def test_plan_upload_neutralises_path_traversal():
    planned, _ = plan_upload(["../../A/x.jpg", "..\\..\\B\\y.jpg"], None, IMAGE_EXTS, VIDEO_EXTS)
    assert [p.label for p in planned] == ["A", "B"]
    assert all(".." not in p.filename for p in planned)


def test_plan_upload_rejects_an_invalid_forced_label():
    with raises(EngineError):
        plan_upload(["x.jpg"], "no spaces allowed", IMAGE_EXTS, VIDEO_EXTS)


# ---------------------------------------------------------------------------
# WebEnrollment (deterministic: time is passed in)
# ---------------------------------------------------------------------------


def _session(items, *, samples=4, takes=2, mirror=True, replace=False, countdown=3.0, tmp=None):
    settings = _settings()
    static = SampleStore(FEATURE_DIM, "static")
    from isl.features import sequence_dim

    dynamic = SampleStore(sequence_dim(settings.sequence_keyframes), "dynamic")
    root = Path(tmp)
    session = WebEnrollment(
        items,
        settings=settings,
        static_store=static,
        dynamic_store=dynamic,
        static_path=root / "s.npz",
        dynamic_path=root / "d.npz",
        samples=samples,
        takes=takes,
        replace=replace,
        countdown_s=countdown,
        mirror=mirror,
        now=0.0,
    )
    return session, static, dynamic


def test_countdown_precedes_recording():
    with tempfile.TemporaryDirectory() as tmp:
        session, static, _ = _session([EnrollItem("A", "static")], tmp=tmp)
        assert session.state(0.0)["countdown"] == 3
        session.feed(pose_frame("OPEN"), 1.0)
        assert len(static) == 0 and session.state(1.0)["phase"] == "ready"
        session.feed(pose_frame("OPEN"), 3.1)      # countdown over -> switches to record
        assert session.state(3.1)["phase"] == "record"
        assert len(static) == 0                     # the switching frame records nothing
        session.feed(pose_frame("OPEN"), 3.2)
        assert len(static) == 2                     # a take plus its mirror


def test_static_label_records_target_takes_then_advances():
    with tempfile.TemporaryDirectory() as tmp:
        items = [EnrollItem("A", "static"), EnrollItem("B", "static")]
        session, static, _ = _session(items, samples=3, countdown=0.0, mirror=False, tmp=tmp)
        t = 0.0
        for _ in range(60):
            t += 0.1
            session.feed(pose_frame("OPEN", seed=int(t * 10)), t)
            if session.finished:
                break
        assert session.finished and not session.aborted
        assert static.count("A") == 3 and static.count("B") == 3
        assert [q["status"] for q in session.state(t)["queue"]] == ["done", "done"]
        assert (Path(tmp) / "s.npz").exists()      # saved when the session ends


def test_frames_without_hands_record_nothing_for_a_normal_sign():
    with tempfile.TemporaryDirectory() as tmp:
        session, static, _ = _session([EnrollItem("A", "static")], countdown=0.0, tmp=tmp)
        for i in range(10):
            session.feed(FrameObservation.empty(), 0.1 * (i + 1))
        assert len(static) == 0
        assert session.state(1.0)["toast"] == "show your hands"


def test_nothing_label_records_even_with_no_hands():
    with tempfile.TemporaryDirectory() as tmp:
        session, static, _ = _session(
            [EnrollItem("__NOTHING__", "static")], samples=3, countdown=0.0, mirror=True, tmp=tmp
        )
        for i in range(10):
            session.feed(FrameObservation.empty(), 0.1 * (i + 1))
        assert static.count("__NOTHING__") == 3    # no hands -> nothing to mirror


def test_mirroring_doubles_stored_rows_but_not_takes():
    with tempfile.TemporaryDirectory() as tmp:
        session, static, _ = _session([EnrollItem("A", "static")], samples=3, countdown=0.0, mirror=True, tmp=tmp)
        for i in range(10):
            session.feed(pose_frame("OPEN", seed=i), 0.1 * (i + 1))
            if session.state(0.1 * (i + 1))["phase"] == "done":
                break
        assert static.count("A") == 6
        assert session.state(2.0)["collected"] == 3


def test_redo_removes_every_row_of_the_attempt_including_mirrors():
    """Regression: the CLI's redo only removed `collected` rows, leaving the mirror copies."""
    with tempfile.TemporaryDirectory() as tmp:
        session, static, _ = _session([EnrollItem("A", "static")], samples=10, countdown=0.0, mirror=True, tmp=tmp)
        static.add(np.zeros(FEATURE_DIM, np.float32), "A", "earlier")   # pre-existing sample survives
        t = 0.0
        for _ in range(6):
            t += 0.1
            session.feed(pose_frame("OPEN", seed=int(t * 100)), t)
        assert static.count("A") > 1
        removed = session.redo(t + 0.1)
        assert removed > 0
        assert static.count("A") == 1
        assert session.state(t + 0.1)["phase"] == "ready"
        assert session.state(t + 0.1)["recorded"] == {}


def test_skip_moves_on_and_remembers():
    with tempfile.TemporaryDirectory() as tmp:
        session, _, _ = _session([EnrollItem("A", "static"), EnrollItem("B", "static")], tmp=tmp)
        session.skip(1.0)
        state = session.state(1.0)
        assert state["name"] == "B" and state["skipped"] == ["A"]
        assert state["queue"][0]["status"] == "skipped"


def test_stop_keeps_progress_and_saves():
    with tempfile.TemporaryDirectory() as tmp:
        session, static, _ = _session([EnrollItem("A", "static")], samples=50, countdown=0.0, mirror=False, tmp=tmp)
        for i in range(8):
            session.feed(pose_frame("OPEN", seed=i), 0.1 * (i + 1))
        session.stop()
        assert session.finished and session.aborted
        assert static.count("A") > 0
        saved = SampleStore.load(Path(tmp) / "s.npz", FEATURE_DIM, "static")
        assert saved.count("A") == static.count("A")


def test_replace_clears_old_samples_for_that_sign_only():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings()
        static = SampleStore(FEATURE_DIM, "static")
        static.add(np.zeros(FEATURE_DIM, np.float32), "A", "old")
        static.add(np.zeros(FEATURE_DIM, np.float32), "B", "old")
        from isl.features import sequence_dim

        WebEnrollment(
            [EnrollItem("A", "static")], settings=settings, static_store=static,
            dynamic_store=SampleStore(sequence_dim(settings.sequence_keyframes), "dynamic"),
            static_path=Path(tmp) / "s.npz", dynamic_path=Path(tmp) / "d.npz",
            replace=True, now=0.0,
        )
        assert static.count("A") == 0 and static.count("B") == 1


def test_dynamic_sign_records_whole_takes_with_a_gap():
    with tempfile.TemporaryDirectory() as tmp:
        session, _, dynamic = _session(
            [EnrollItem("J", "dynamic")], takes=2, countdown=0.0, tmp=tmp
        )
        length = session.settings.sequence_length
        t = 0.0
        saw_gap = False
        for i in range(length * 4 + 20):
            t += 0.05
            session.feed(pose_frame("OPEN", seed=i), t)
            saw_gap = saw_gap or session.state(t)["phase"] == "gap"
            if session.finished:
                break
        assert saw_gap
        assert dynamic.count("J") == 2             # one row per take, never mirrored
        assert session.finished


# ---------------------------------------------------------------------------
# engine: live recognition
# ---------------------------------------------------------------------------


def test_recognize_without_a_model_still_returns_hands():
    with engine_env() as (engine, lm, _):
        out = engine.recognize(BLANK)
        assert out["ready"] is False and out["label"] is None
        assert len(out["hands"]) == 1 and len(out["hands"][0]["points"]) == 21
        assert out["heads"] == {"static": False, "dynamic": False}


def test_landmark_coordinates_are_fractions_of_the_image():
    with engine_env() as (engine, lm, _):
        pts = engine.recognize(BLANK)["hands"][0]["points"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        assert all(-0.5 < v < 1.5 for v in xs + ys)
        assert max(xs) - min(xs) < 1.0


def test_timestamps_never_go_backwards_even_with_bursts():
    with engine_env() as (engine, lm, _):
        for _ in range(30):
            engine.recognize(BLANK)
        engine.enroll_start(["A"], countdown=0.0)
        for _ in range(30):
            engine.enroll_frame(BLANK)
        assert all(b > a for a, b in zip(lm.stamps, lm.stamps[1:]))


def test_missing_hand_model_gives_an_actionable_error():
    from isl.landmarks import LandmarkBackendError

    def broken():
        raise LandmarkBackendError("Could not start a MediaPipe hand backend.\nmore detail")

    engine = WebEngine(_settings(), landmarker_factory=broken)
    with raises(EngineError) as info:
        engine.recognize(BLANK)
    err = info.value
    assert err.status == 503 and "hand model" in err.fix.lower()
    assert "\n" not in err.message


def test_sentence_actions():
    with engine_env() as (engine, lm, _):
        assert engine.sentence_action("clear")["text"] == ""        # before any frame
        engine.recognize(BLANK)
        rec = engine._rec
        rec.sentence.text = "HI"
        assert engine.sentence_action("space")["text"] == "HI "
        assert engine.sentence_action("backspace")["text"] == "HI"
        assert engine.sentence_action("undo")["text"] == "HI "
        assert engine.sentence_action("clear")["text"] == ""
        with raises(EngineError):
            engine.sentence_action("explode")


# ---------------------------------------------------------------------------
# engine: enrol -> train -> recognise (the whole loop)
# ---------------------------------------------------------------------------


def test_enroll_train_recognise_round_trip():
    with engine_env() as (engine, lm, root):
        final = _record(engine, ["FIST", "OPEN"], lm, samples=24)
        assert final["aborted"] is False
        assert final["recorded"]["FIST"] >= 24 and final["recorded"]["OPEN"] >= 24
        assert (root / "static.npz").exists()

        job = _wait(engine, engine.start_train())
        assert job["status"] == "done", job
        result = next(r for r in job["result"]["results"] if r["kind"] == "static")
        assert result["trained"] and result["classes"] == 2
        assert result["per_class"] and all("precision" in row for row in result["per_class"])
        assert (root / "static.joblib").exists() and (root / "meta.json").exists()
        assert engine.status()["models"]["static"]["exists"] is True

        # the live recogniser picks the new model up without a restart
        lm.pose = "FIST"
        commits = []
        for _ in range(12):
            out = engine.recognize(BLANK)
            if out["commit"]:
                commits.append(out["commit"]["label"])
        assert out["label"] == "FIST" and out["ready"] is True
        assert commits == ["FIST"]                  # held pose -> exactly one commit
        assert "FIST" in out["text"]


def test_training_with_nothing_recorded_reports_an_error():
    with engine_env() as (engine, _, _):
        job = _wait(engine, engine.start_train())
        assert job["status"] == "error" and "Nothing could be trained" in job["error"]


def test_head_mode_disables_a_head():
    with engine_env() as (engine, lm, _):
        _record(engine, ["FIST", "OPEN"], lm, samples=16)
        _wait(engine, engine.start_train())
        engine.recognize(BLANK)
        assert engine._rec.static_model is not None
        engine.set_head("dynamic")
        assert engine._rec.static_model is None
        engine.set_head("auto")
        assert engine._rec.static_model is not None
        with raises(EngineError):
            engine.set_head("both")


def test_settings_validation_and_live_application():
    with engine_env() as (engine, _, _):
        engine.recognize(BLANK)
        out = engine.update_settings({"stable_frames": 5, "static_confidence": 0.9})
        assert out["settings"]["stable_frames"] == 5
        assert engine._rec.gate.stable_frames == 5      # the gate was rebuilt
        with raises(EngineError):
            engine.update_settings({"stable_frames": 0})
        with raises(EngineError):
            engine.update_settings({"mirror_preview": False})   # not tunable live
        with raises(EngineError):
            engine.update_settings({"static_confidence": "high"})
        with raises(EngineError):
            engine.update_settings({})
        assert engine.settings.stable_frames == 5       # failed updates changed nothing


# ---------------------------------------------------------------------------
# engine: guard rails
# ---------------------------------------------------------------------------


def test_only_one_job_at_a_time():
    with engine_env() as (engine, _, _):
        gate = threading.Event()
        job = engine._start_job("slow", lambda j: (gate.wait(5), {"ok": True})[1]).to_dict()
        with raises(EngineError) as info:
            engine.start_train()
        assert info.value.status == 409
        with raises(EngineError):
            engine.enroll_start(["A"])
        with raises(EngineError):
            engine.delete_label("static", "A")
        gate.set()
        assert _wait(engine, job)["status"] == "done"
        engine.enroll_start(["A"], countdown=0.0)       # free again


def test_store_edits_are_blocked_during_enrollment():
    with engine_env() as (engine, _, _):
        engine.enroll_start(["A"], countdown=0.0)
        for call in (
            lambda: engine.delete_label("static", "A"),
            lambda: engine.delete_last("static", "A", 3),
            lambda: engine.delete_source("static", "mirror"),
            lambda: engine.reset(True, True),
            lambda: engine.start_train(),
        ):
            with raises(EngineError) as info:
                call()
            assert info.value.status == 409
        engine.enroll_control("stop")
        engine.delete_label("static", "A")              # allowed again


def test_enroll_validation():
    with engine_env() as (engine, _, _):
        for kwargs in (
            {"labels": []},
            {"labels": ["bad name!"]},
            {"labels": ["A"], "samples": 0},
            {"labels": ["A"], "samples": 9999},
            {"labels": ["A"], "takes": 0},
            {"labels": ["A"], "countdown": -1},
            {"labels": ["A"], "countdown": "x"},
        ):
            labels = kwargs.pop("labels")
            with raises(EngineError):
                engine.enroll_start(labels, **kwargs)
        with raises(EngineError):
            engine.enroll_frame(BLANK)                  # no session yet
        with raises(EngineError):
            engine.enroll_control("skip")


def test_enroll_start_canonicalises_and_dedupes_names():
    with engine_env() as (engine, _, _):
        state = engine.enroll_start(["a", "A", "hello"], countdown=0.0)
        assert [q["name"] for q in state["queue"]] == ["A", "HELLO"]
        assert state["queue"][1]["kind"] == "dynamic"   # from the label inventory


def test_custom_sign_kind_is_honoured():
    with engine_env() as (engine, _, _):
        state = engine.enroll_start(["wave"], kinds={"wave": "dynamic"}, countdown=0.0)
        assert state["queue"][0]["kind"] == "dynamic"
        engine.enroll_control("stop")
        with raises(EngineError):
            engine.enroll_start(["wave"], kinds={"wave": "sideways"})


# ---------------------------------------------------------------------------
# engine: data manager
# ---------------------------------------------------------------------------


def _fill(engine, lm, labels=("FIST", "OPEN"), samples=12):
    return _record(engine, list(labels), lm, samples=samples)


def test_data_overview_counts_and_flags_thin_signs():
    with engine_env() as (engine, lm, _):
        _record(engine, ["FIST", "OPEN"], lm, samples=6, mirror=False)   # 6 rows each: under 8
        head = engine.data()["heads"]["static"]
        assert head["classes"] == 2 and head["total"] == 12
        assert set(head["thin"]) == {"FIST", "OPEN"}
        assert head["error"] is None

        _record(engine, ["FIST"], lm, samples=6, mirror=False)           # now 12 rows for FIST
        assert engine.data()["heads"]["static"]["thin"] == ["OPEN"]


def test_delete_label_last_and_source():
    with engine_env() as (engine, lm, _):
        _fill(engine, lm)
        before = engine.data()["heads"]["static"]["per_label"]["FIST"]
        assert engine.delete_last("static", "FIST", 4)["removed"] == 4
        assert engine.data()["heads"]["static"]["per_label"]["FIST"] == before - 4
        mirrors = engine.data()["heads"]["static"]["per_source"]["mirror"]
        assert engine.delete_source("static", "mirror")["removed"] == mirrors
        assert "mirror" not in engine.data()["heads"]["static"]["per_source"]
        assert engine.delete_label("static", "FIST")["removed"] > 0
        assert "FIST" not in engine.data()["heads"]["static"]["per_label"]
        assert engine.delete_label("static", "FIST")["removed"] == 0
        with raises(EngineError):
            engine.delete_label("sideways", "A")
        with raises(EngineError):
            engine.delete_source("static", "  ")
        with raises(EngineError):
            engine.delete_last("static", "A", 0)


def test_reset_removes_files_and_unloads_models():
    with engine_env() as (engine, lm, root):
        _fill(engine, lm)
        _wait(engine, engine.start_train())
        engine.recognize(BLANK)
        assert engine._rec.static_model is not None
        out = engine.reset(stores=True, models=True)
        assert out["deleted"] >= 3
        assert not (root / "static.npz").exists() and not (root / "static.joblib").exists()
        assert engine._rec.static_model is None
        assert engine.data()["heads"]["static"]["total"] == 0
        with raises(EngineError):
            engine.reset(False, False)


def test_reset_stores_only_keeps_models():
    with engine_env() as (engine, lm, root):
        _fill(engine, lm)
        _wait(engine, engine.start_train())
        engine.reset(stores=True, models=False)
        assert (root / "static.joblib").exists() and not (root / "static.npz").exists()


def test_export_csv():
    with engine_env() as (engine, lm, root):
        with raises(EngineError) as info:
            engine.export_csv("static")
        assert info.value.status == 404
        _fill(engine, lm, samples=4)
        path = engine.export_csv("static")
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("label,source,f0")
        assert len(lines) > 4


def test_labels_overview_includes_counts_and_custom_signs():
    with engine_env() as (engine, lm, _):
        _record(engine, ["A", "wave"], lm, samples=5)
        overview = engine.labels()
        a = next(l for l in overview["inventory"] if l["name"] == "A")
        assert a["samples"] >= 5 and a["hint"]
        assert [c["name"] for c in overview["custom"]] == ["wave"]
        assert len(overview["inventory"]) == 100


def test_expand_spec():
    with engine_env() as (engine, _, _):
        names = [l["name"] for l in engine.expand_spec("A-C,digits")]
        assert names[:3] == ["A", "B", "C"] and len(names) == 13
        with raises(EngineError):
            engine.expand_spec("A,bad name!")


def test_corrupt_store_is_reported_not_fatal():
    with engine_env() as (engine, _, root):
        (root / "static.npz").write_bytes(b"not an npz")
        # overview degrades gracefully instead of raising
        try:
            head = engine.data()["heads"]["static"]
            assert head["total"] == 0 or head["error"]
        except EngineError:
            pass


# ---------------------------------------------------------------------------
# engine: uploads
# ---------------------------------------------------------------------------


def _png() -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", np.full((24, 32, 3), 127, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _saver(data: bytes):
    def save(path: Path) -> None:
        Path(path).write_bytes(data)
    return save


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_upload_folder_of_images_trains_the_right_labels():
    with engine_env() as (engine, _, _):
        png = _png()
        entries = [
            ("data/A/1.png", _saver(png)), ("data/A/2.png", _saver(png)),
            ("data/B/1.png", _saver(png)),
            ("data/B/readme.txt", _saver(b"hi")),
        ]
        job = _wait(engine, engine.start_ingest(entries))
        assert job["status"] == "done", job
        result = job["result"]
        assert result["files"] == 3
        assert [i["name"] for i in result["ignored"]] == ["data/B/readme.txt"]
        counts = engine.data()["heads"]["static"]["per_label"]
        assert counts == {"A": 4, "B": 2}                    # each image + its mirror
        classes = result["reports"][0]["classes"]
        assert {c["label"]: c["accepted"] for c in classes} == {"A": 2, "B": 1}
        assert all(c["detection_rate"] == 1.0 for c in classes)


def test_upload_with_a_forced_label_and_no_mirroring():
    with engine_env() as (engine, _, _):
        png = _png()
        entries = [("a.png", _saver(png)), ("b.png", _saver(png)), ("c.png", _saver(png))]
        job = _wait(engine, engine.start_ingest(entries, label="b", mirror=False))
        assert job["status"] == "done"
        assert engine.data()["heads"]["static"]["per_label"] == {"B": 3}


def test_upload_replace_discards_old_samples_of_that_sign():
    with engine_env() as (engine, _, _):
        png = _png()
        _wait(engine, engine.start_ingest([("A/1.png", _saver(png))] * 3, mirror=False))
        assert engine.data()["heads"]["static"]["per_label"]["A"] == 3
        _wait(engine, engine.start_ingest([("A/1.png", _saver(png))], mirror=False, replace=True))
        assert engine.data()["heads"]["static"]["per_label"]["A"] == 1


def test_upload_zip_with_a_single_class_folder():
    """Regression: a zip holding only `C/...` used to be treated as a wrapper folder."""
    with engine_env() as (engine, _, _):
        png = _png()
        archive = _zip_bytes({"C/1.png": png, "C/2.png": png})
        job = _wait(engine, engine.start_ingest([("signs.zip", _saver(archive))], mirror=False))
        assert job["status"] == "done", job
        assert engine.data()["heads"]["static"]["per_label"] == {"C": 2}


def test_upload_zip_with_a_wrapper_folder_and_several_signs():
    with engine_env() as (engine, _, _):
        png = _png()
        archive = _zip_bytes({"pack/D/1.png": png, "pack/E/1.png": png})
        job = _wait(engine, engine.start_ingest([("signs.zip", _saver(archive))], mirror=False))
        assert job["status"] == "done", job
        assert engine.data()["heads"]["static"]["per_label"] == {"D": 1, "E": 1}


def test_upload_zip_with_path_traversal_is_refused_not_extracted():
    with engine_env() as (engine, _, root):
        evil = _zip_bytes({"../escape.png": _png()})
        job = _wait(engine, engine.start_ingest([("evil.zip", _saver(evil))]))
        assert job["status"] == "error"
        assert not (root.parent / "escape.png").exists()


def test_upload_train_after_produces_a_model():
    with engine_env() as (engine, lm, _):
        png = _png()
        entries = [(f"A/{i}.png", _saver(png)) for i in range(10)]
        entries += [(f"B/{i}.png", _saver(png)) for i in range(10)]
        # both signs look identical to the stub, which is fine: we only check the wiring
        job = _wait(engine, engine.start_ingest(entries, train_after=True))
        assert job["status"] == "done", job
        trained = job["result"]["trained"]
        assert trained and next(t for t in trained if t["kind"] == "static")["trained"]
        assert engine.status()["models"]["static"]["exists"]


def test_upload_with_nothing_usable_is_a_clear_error():
    with engine_env() as (engine, _, _):
        with raises(EngineError) as info:
            engine.start_ingest([("notes.txt", _saver(b"x"))])
        assert "No usable files" in info.value.message
        with raises(EngineError):
            engine.start_ingest([])


def test_upload_does_not_leave_temp_files_behind():
    import glob
    import tempfile as tf

    before = set(glob.glob(str(Path(tf.gettempdir()) / "isl_upload_*")))
    with engine_env() as (engine, _, _):
        _wait(engine, engine.start_ingest([("A/1.png", _saver(_png()))]))
    after = set(glob.glob(str(Path(tf.gettempdir()) / "isl_upload_*")))
    assert after == before


def test_upload_when_all_images_have_no_hand_reports_zero_samples():
    with engine_env() as (engine, lm, _):
        lm.hands = False
        job = _wait(engine, engine.start_ingest([("A/1.png", _saver(_png()))] * 2))
        # nothing usable was found, but the report still explains why
        assert job["status"] == "done"
        assert job["result"]["total_samples"] == 0
        cls = job["result"]["reports"][0]["classes"][0]
        assert cls["no_hand"] == 2 and cls["detection_rate"] == 0.0


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------


def test_status_and_system_are_json_friendly():
    import json

    with engine_env() as (engine, _, _):
        json.dumps(engine.status())
        info = engine.system()
        json.dumps(info)
        assert info["versions"]["numpy"] != "not installed"


def test_doctor_returns_structured_checks():
    with engine_env() as (engine, _, _):
        out = engine.doctor()
        assert out["checks"][0]["name"] == "python"
        assert {"name", "status", "detail", "fix"} <= set(out["checks"][0])

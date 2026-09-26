"""Training from uploaded images: folder walking, mirroring, reporting."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import numpy as np

from _compat import raises
from conftest import POSE_RECIPES, pose_frame

from isl.config import Settings
from isl.dataset import SampleStore
from isl.features import FEATURE_DIM
from isl.ingest import extract_zip, ingest_images
from isl.landmarks import FrameObservation


class ScriptedLandmarker:
    """Returns a pose for every file whose name does not contain 'blank'."""

    def __init__(self) -> None:
        self.calls = 0
        self.closed = False
        self.backend = "stub"
        self.blank_next = False

    def detect(self, frame, timestamp_ms: int = 0) -> FrameObservation:
        self.calls += 1
        if self.blank_next:
            return FrameObservation.empty()
        return pose_frame("OPEN", seed=self.calls)

    def close(self) -> None:
        self.closed = True


def _make_png(path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((48, 64, 3), 127, dtype=np.uint8)
    cv2.imwrite(str(path), image)


def _sample_tree(root: Path, classes=("A", "B"), per_class: int = 3) -> None:
    for name in classes:
        for i in range(per_class):
            _make_png(root / name / f"img{i}.png")


def test_ingest_walks_one_folder_per_label():
    settings = Settings()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root)
        store, report = ingest_images(
            root,
            store=SampleStore(FEATURE_DIM, "static"),
            settings=settings,
            landmarker=ScriptedLandmarker(),
            mirror=False,
        )

    assert sorted(store.labels) == ["A", "B"]
    assert store.count("A") == 3
    assert report.total_samples == 6
    assert all(c.detection_rate == 1.0 for c in report.classes)


def test_mirroring_doubles_the_samples():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root, classes=("A",), per_class=4)
        store, report = ingest_images(
            root,
            store=SampleStore(FEATURE_DIM, "static"),
            settings=Settings(),
            landmarker=ScriptedLandmarker(),
            mirror=True,
        )

    assert store.count("A") == 8
    assert report.classes[0].samples == 8
    assert store.stats().per_source["mirror"] == 4


def test_provenance_is_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root, classes=("A",), per_class=2)
        store, _ = ingest_images(
            root,
            store=SampleStore(FEATURE_DIM, "static"),
            settings=Settings(),
            landmarker=ScriptedLandmarker(),
            mirror=False,
        )
    assert store.stats().per_source["image"] == 2


def test_undetected_hands_are_counted_not_dropped_silently():
    landmarker = ScriptedLandmarker()
    landmarker.blank_next = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root, classes=("A",), per_class=5)
        store, report = ingest_images(
            root,
            store=SampleStore(FEATURE_DIM, "static"),
            settings=Settings(),
            landmarker=landmarker,
            mirror=False,
        )

    assert len(store) == 0
    entry = report.classes[0]
    assert entry.files == 5
    assert entry.no_hand == 5
    assert entry.detection_rate == 0.0
    assert "low detection rate" in report.format()


def test_only_filter_restricts_which_classes_are_imported():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root, classes=("A", "B", "C"))
        store, _ = ingest_images(
            root,
            store=SampleStore(FEATURE_DIM, "static"),
            settings=Settings(),
            landmarker=ScriptedLandmarker(),
            mirror=False,
            only={"B"},
        )
    assert store.labels == ["B"]


def test_replace_discards_previous_samples_for_that_label():
    store = SampleStore(FEATURE_DIM, "static")
    for _ in range(9):
        store.add(np.zeros(FEATURE_DIM, dtype=np.float32), "A", "old")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root, classes=("A",), per_class=2)
        store, _ = ingest_images(
            root,
            store=store,
            settings=Settings(),
            landmarker=ScriptedLandmarker(),
            mirror=False,
            replace=True,
        )
    assert store.count("A") == 2


def test_empty_folders_are_reported_as_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _sample_tree(root, classes=("A",), per_class=2)
        (root / "EMPTY").mkdir()
        _, report = ingest_images(
            root,
            store=SampleStore(FEATURE_DIM, "static"),
            settings=Settings(),
            landmarker=ScriptedLandmarker(),
            mirror=False,
        )
    assert "EMPTY" in report.skipped_dirs


def test_missing_root_raises_a_clear_error():
    with raises(FileNotFoundError):
        ingest_images(
            Path("/definitely/not/here"),
            store=SampleStore(FEATURE_DIM, "static"),
            landmarker=ScriptedLandmarker(),
        )


class TestZip:
    def test_extracts_and_descends_into_a_single_wrapper_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "signs.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("dataset/A/one.png", b"x")
                zf.writestr("dataset/B/two.png", b"y")
            extracted = extract_zip(archive)
            names = sorted(p.name for p in extracted.iterdir())
        assert names == ["A", "B"]

    def test_path_traversal_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "evil.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../../escaped.txt", b"nope")
            with raises(ValueError):
                extract_zip(archive)

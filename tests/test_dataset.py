"""The sample store: persistence, editing, and the guards that stop bad data."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from _compat import raises

from isl.dataset import SampleStore

DIM = 12


def _store(n_per_label: int = 5, labels=("A", "B")) -> SampleStore:
    store = SampleStore(DIM, "static")
    rng = np.random.default_rng(0)
    for i, label in enumerate(labels):
        for _ in range(n_per_label):
            store.add(rng.normal(i, 0.1, DIM).astype(np.float32), label, "webcam")
    return store


def test_add_and_count():
    store = _store()
    assert len(store) == 10
    assert store.labels == ["A", "B"]
    assert store.count("A") == 5
    assert store.count("MISSING") == 0


def test_arrays_shapes_line_up():
    X, y = _store().arrays()
    assert X.shape == (10, DIM)
    assert y.shape == (10,)
    assert X.dtype == np.float32


def test_empty_store_returns_well_formed_arrays():
    X, y = SampleStore(DIM).arrays()
    assert X.shape == (0, DIM)
    assert y.shape == (0,)


def test_wrong_width_is_rejected():
    store = SampleStore(DIM)
    with raises(ValueError):
        store.add(np.zeros(DIM + 1, dtype=np.float32), "A")


def test_non_finite_values_are_rejected():
    store = SampleStore(DIM)
    bad = np.zeros(DIM, dtype=np.float32)
    bad[3] = np.nan
    with raises(ValueError):
        store.add(bad, "A")
    bad[3] = np.inf
    with raises(ValueError):
        store.add(bad, "A")


def test_remove_label():
    store = _store()
    assert store.remove_label("A") == 5
    assert store.labels == ["B"]
    assert len(store) == 5


def test_remove_last_is_an_undo():
    store = _store()
    assert store.remove_last("A", 2) == 2
    assert store.count("A") == 3
    assert store.count("B") == 5
    assert store.remove_last("A", 99) == 3
    assert store.count("A") == 0


def test_remove_by_source_prefix():
    store = _store()
    store.add(np.zeros(DIM, dtype=np.float32), "C", "image:photo.jpg")
    store.add(np.zeros(DIM, dtype=np.float32), "C", "image:other.jpg")
    assert store.remove_source_prefix("image:") == 2
    assert "C" not in store.labels


def test_thin_labels_flags_starved_classes():
    store = SampleStore(DIM)
    for _ in range(20):
        store.add(np.zeros(DIM, dtype=np.float32), "RICH")
    for _ in range(3):
        store.add(np.zeros(DIM, dtype=np.float32), "POOR")
    assert store.thin_labels(8) == ["POOR"]


def test_stats_summarise_correctly():
    store = _store()
    store.add(np.zeros(DIM, dtype=np.float32), "A", "image:x.jpg")
    stats = store.stats()
    assert stats.total == 11
    assert stats.per_label["A"] == 6
    assert stats.per_source["webcam"] == 10
    assert stats.per_source["image"] == 1
    assert "A" in stats.format("title")


class TestPersistence:
    def test_round_trip_preserves_everything(self):
        store = _store()
        store.add(np.full(DIM, 7.0, dtype=np.float32), "C", "image:pic.png")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.npz"
            store.save(path)
            assert not store.dirty
            loaded = SampleStore.load(path, DIM, "static")

        assert len(loaded) == len(store)
        assert loaded.labels == store.labels
        X0, y0 = store.arrays()
        X1, y1 = loaded.arrays()
        np.testing.assert_allclose(X0, X1)
        assert list(y0) == list(y1)
        assert loaded.stats().per_source["image"] == 1

    def test_loading_a_missing_file_gives_an_empty_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded = SampleStore.load(Path(tmp) / "nope.npz", DIM)
        assert len(loaded) == 0

    def test_width_mismatch_is_caught_on_load(self):
        store = _store()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.npz"
            store.save(path)
            with raises(ValueError):
                SampleStore.load(path, DIM + 5, "static")

    def test_csv_export_has_a_row_per_sample(self):
        store = _store()
        with tempfile.TemporaryDirectory() as tmp:
            path = store.export_csv(Path(tmp) / "out.csv")
            lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 11  # header + 10
        assert lines[0].startswith("label,source,f0")


def test_dirty_flag_tracks_unsaved_changes():
    store = SampleStore(DIM)
    assert not store.dirty
    store.add(np.zeros(DIM, dtype=np.float32), "A")
    assert store.dirty
    with tempfile.TemporaryDirectory() as tmp:
        store.save(Path(tmp) / "s.npz")
    assert not store.dirty

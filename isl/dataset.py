"""The sample store.

Every recorded example - from the webcam, from an uploaded image, from a video
- lands in a :class:`SampleStore`. Stores are plain ``.npz`` files so they are
easy to inspect, back up, share and version.

Each sample carries its provenance (``webcam``, ``image:<path>``, ``video:...``,
``mirror``, ``jitter``) so you can audit where a class's data came from and
delete a bad import without touching anything else.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class StoreStats:
    total: int
    per_label: dict[str, int]
    per_source: dict[str, int]
    feature_dim: int

    def format(self, title: str = "") -> str:
        lines = []
        if title:
            lines.append(title)
        if not self.total:
            lines.append("  (empty)")
            return "\n".join(lines)
        lines.append(f"  samples: {self.total}   classes: {len(self.per_label)}   dim: {self.feature_dim}")
        width = max((len(k) for k in self.per_label), default=5)
        for label, count in sorted(self.per_label.items(), key=lambda kv: (-kv[1], kv[0])):
            bar = "#" * min(40, max(1, count // max(1, self.total // 200 or 1)))
            lines.append(f"    {label:<{width}}  {count:>5}  {bar}")
        lines.append("  sources: " + ", ".join(f"{k}={v}" for k, v in sorted(self.per_source.items())))
        return "\n".join(lines)


class SampleStore:
    """A growable, labelled set of fixed-width feature vectors."""

    def __init__(self, feature_dim: int, kind: str = "static") -> None:
        self.feature_dim = int(feature_dim)
        self.kind = kind
        self._X: list[np.ndarray] = []
        self._y: list[str] = []
        self._src: list[str] = []
        self._ts: list[float] = []
        self._dirty = False

    # -- basics -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._y)

    @property
    def labels(self) -> list[str]:
        return sorted(set(self._y))

    @property
    def dirty(self) -> bool:
        return self._dirty

    def add(self, vector: np.ndarray, label: str, source: str = "webcam") -> None:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.feature_dim:
            raise ValueError(
                f"feature width mismatch: got {vector.shape[0]}, store holds {self.feature_dim}. "
                "The store was built with a different feature version - retrain from scratch "
                "or migrate it with `python -m isl reset --stores`."
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError("feature vector contains NaN or inf")
        self._X.append(vector)
        self._y.append(label)
        self._src.append(source)
        self._ts.append(time.time())
        self._dirty = True

    def add_many(self, vectors: np.ndarray, label: str, source: str = "webcam") -> int:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        for row in vectors:
            self.add(row, label, source)
        return len(vectors)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(X, y)`` as arrays. ``y`` holds label strings."""
        if not self._y:
            return (
                np.zeros((0, self.feature_dim), dtype=np.float32),
                np.zeros((0,), dtype="<U64"),
            )
        return np.stack(self._X).astype(np.float32), np.asarray(self._y, dtype="<U64")

    # -- editing ----------------------------------------------------------

    def count(self, label: str) -> int:
        return sum(1 for y in self._y if y == label)

    def remove_label(self, label: str) -> int:
        keep = [i for i, y in enumerate(self._y) if y != label]
        removed = len(self._y) - len(keep)
        if removed:
            self._reindex(keep)
        return removed

    def remove_source_prefix(self, prefix: str) -> int:
        keep = [i for i, s in enumerate(self._src) if not s.startswith(prefix)]
        removed = len(self._y) - len(keep)
        if removed:
            self._reindex(keep)
        return removed

    def remove_last(self, label: str, n: int) -> int:
        """Drop the ``n`` most recent samples of a label. Undo for a bad take."""
        indices = [i for i, y in enumerate(self._y) if y == label]
        drop = set(indices[-n:]) if n > 0 else set()
        if not drop:
            return 0
        keep = [i for i in range(len(self._y)) if i not in drop]
        self._reindex(keep)
        return len(drop)

    def _reindex(self, keep: list[int]) -> None:
        self._X = [self._X[i] for i in keep]
        self._y = [self._y[i] for i in keep]
        self._src = [self._src[i] for i in keep]
        self._ts = [self._ts[i] for i in keep]
        self._dirty = True

    # -- stats ------------------------------------------------------------

    def stats(self) -> StoreStats:
        sources = Counter(s.split(":", 1)[0] for s in self._src)
        return StoreStats(
            total=len(self._y),
            per_label=dict(Counter(self._y)),
            per_source=dict(sources),
            feature_dim=self.feature_dim,
        )

    def thin_labels(self, minimum: int) -> list[str]:
        """Labels with fewer than ``minimum`` samples."""
        counts = Counter(self._y)
        return sorted(lab for lab, n in counts.items() if n < minimum)

    # -- persistence ------------------------------------------------------

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        X, y = self.arrays()
        # np.savez_compressed appends ".npz" when handed a path that lacks it,
        # which would break the atomic rename below. A file handle does not.
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh,
                X=X,
                y=y,
                src=np.asarray(self._src, dtype="<U256"),
                ts=np.asarray(self._ts, dtype=np.float64),
                meta=np.asarray([json.dumps({"kind": self.kind, "feature_dim": self.feature_dim})]),
            )
        tmp.replace(path)
        self._dirty = False
        return path

    @classmethod
    def load(cls, path: Path, feature_dim: int, kind: str = "static") -> "SampleStore":
        path = Path(path)
        store = cls(feature_dim, kind)
        if not path.exists():
            return store
        with np.load(path, allow_pickle=False) as data:
            meta = {}
            if "meta" in data:
                try:
                    meta = json.loads(str(data["meta"][0]))
                except (json.JSONDecodeError, IndexError):
                    meta = {}
            stored_dim = int(meta.get("feature_dim", feature_dim))
            if stored_dim != feature_dim:
                raise ValueError(
                    f"{path.name} was written with feature width {stored_dim}, but this build "
                    f"uses {feature_dim}. Re-import your data, or keep the old store aside."
                )
            X = data["X"]
            y = data["y"]
            src = data["src"] if "src" in data else np.asarray(["unknown"] * len(y))
            ts = data["ts"] if "ts" in data else np.zeros(len(y))
        store._X = [np.asarray(row, dtype=np.float32) for row in X]
        store._y = [str(v) for v in y]
        store._src = [str(v) for v in src]
        store._ts = [float(v) for v in ts]
        store._dirty = False
        return store

    def export_csv(self, path: Path) -> Path:
        """Human-readable dump, handy for sanity checks and sharing."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        X, y = self.arrays()
        header = ["label", "source"] + [f"f{i}" for i in range(self.feature_dim)]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(",".join(header) + "\n")
            for row, label, src in zip(X, y, self._src):
                fh.write(f"{label},{src}," + ",".join(f"{v:.6g}" for v in row) + "\n")
        return path

"""The classifier.

A single neural net is the obvious choice, but it has a bad property for this
project: it is useless until you have collected a lot of data, which makes the
"teach it a new sign right now" feature feel broken. A nearest-neighbour model
has the opposite profile - correct from the first example, mediocre at scale.

:class:`SignClassifier` runs both and blends their probabilities. One sample of
a brand new sign is enough to start recognising it; as the sample count grows
the MLP takes over and the accuracy keeps climbing. Below
``min_samples_for_mlp`` samples the kNN carries the prediction alone, because
an under-trained net produces confident nonsense.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SETTINGS, Settings
from .features import FEATURE_VERSION


@dataclass
class FitReport:
    samples: int
    classes: int
    seconds: float
    train_accuracy: float
    used_mlp: bool
    notes: list[str] = field(default_factory=list)

    def format(self) -> str:
        head = (
            f"fitted {self.samples} samples over {self.classes} classes "
            f"in {self.seconds:.2f}s  (train acc {self.train_accuracy:.1%}, "
            f"{'kNN+MLP' if self.used_mlp else 'kNN only'})"
        )
        return "\n".join([head] + [f"  note: {n}" for n in self.notes])


class NotFittedError(RuntimeError):
    pass


class SignClassifier:
    """Blended kNN + MLP classifier over fixed-width feature vectors."""

    def __init__(self, kind: str, feature_dim: int, settings: Settings | None = None) -> None:
        self.kind = kind
        self.feature_dim = int(feature_dim)
        self.settings = settings or SETTINGS
        self.labels: list[str] = []
        self.feature_version = FEATURE_VERSION
        self._knn: KNeighborsClassifier | None = None
        self._mlp: Pipeline | None = None
        self._knn_scaler: StandardScaler | None = None
        self._fitted = False
        self._sample_count = 0

    # -- state ------------------------------------------------------------

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def n_classes(self) -> int:
        return len(self.labels)

    @property
    def n_samples(self) -> int:
        return self._sample_count

    def _check_ready(self) -> None:
        if not self._fitted:
            raise NotFittedError(
                f"the {self.kind} model has not been trained yet - "
                "run `python -m isl train` or press ENTER in the live app's train mode"
            )

    # -- training ---------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> FitReport:
        started = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(str)

        if X.ndim != 2 or X.shape[1] != self.feature_dim:
            raise ValueError(f"expected X with {self.feature_dim} columns, got {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} labels")
        if len(X) == 0:
            raise ValueError("cannot train on an empty dataset")

        if not np.all(np.isfinite(X)):
            bad = int((~np.isfinite(X)).any(axis=1).sum())
            raise ValueError(f"{bad} sample(s) contain NaN or inf - re-import that data")

        self.labels = sorted(set(y.tolist()))
        self._sample_count = len(X)
        notes: list[str] = []

        # -- kNN head: always trained, always available ------------------
        self._knn_scaler = StandardScaler().fit(X)
        Xs = self._knn_scaler.transform(X)
        k = max(1, min(self.settings.knn_neighbours, len(X)))
        # Never let k exceed the smallest class, or rare classes get outvoted.
        smallest = min((int((y == lab).sum()) for lab in self.labels), default=1)
        k = max(1, min(k, smallest))
        self._knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean")
        self._knn.fit(Xs, y)

        # -- MLP head: only once there is enough data --------------------
        enough = len(X) >= self.settings.min_samples_for_mlp and len(self.labels) >= 2
        if enough:
            steps: list = [("scale", StandardScaler())]
            n_components = min(self.feature_dim, len(X) - 1, 192)
            if self.feature_dim > 256 and n_components >= 8:
                steps.append(("pca", PCA(n_components=n_components, random_state=self.settings.random_state)))
                notes.append(f"PCA to {n_components} dims (input width {self.feature_dim})")
            steps.append((
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=tuple(self.settings.mlp_hidden),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size=min(64, max(8, len(X) // 8)),
                    learning_rate_init=1e-3,
                    max_iter=self.settings.mlp_max_iter,
                    early_stopping=False,
                    random_state=self.settings.random_state,
                ),
            ))
            self._mlp = Pipeline(steps)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                self._mlp.fit(X, y)
            if not getattr(self._mlp.named_steps["mlp"], "n_iter_", 0) < self.settings.mlp_max_iter:
                notes.append("MLP hit max_iter - more epochs or more data may help")
        else:
            self._mlp = None
            notes.append(
                f"kNN only ({len(X)} samples, {len(self.labels)} classes); "
                f"the MLP starts at {self.settings.min_samples_for_mlp} samples"
            )

        self._fitted = True
        preds = self.predict_batch(X)
        accuracy = float((preds == y).mean())
        return FitReport(
            samples=len(X),
            classes=len(self.labels),
            seconds=time.perf_counter() - started,
            train_accuracy=accuracy,
            used_mlp=self._mlp is not None,
            notes=notes,
        )

    # -- inference --------------------------------------------------------

    def _align(self, proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
        """Re-index a head's probabilities onto ``self.labels`` order."""
        out = np.zeros((proba.shape[0], len(self.labels)), dtype=np.float64)
        index = {lab: i for i, lab in enumerate(self.labels)}
        for col, lab in enumerate(classes):
            pos = index.get(str(lab))
            if pos is not None:
                out[:, pos] = proba[:, col]
        return out

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        self._check_ready()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"expected {self.feature_dim} features, got {X.shape[1]}")

        knn_p = self._align(self._knn.predict_proba(self._knn_scaler.transform(X)), self._knn.classes_)
        if self._mlp is None:
            blended = knn_p
        else:
            mlp_p = self._align(self._mlp.predict_proba(X), self._mlp.classes_)
            w = float(np.clip(self.settings.knn_blend, 0.0, 1.0))
            blended = w * knn_p + (1.0 - w) * mlp_p

        total = blended.sum(axis=1, keepdims=True)
        total[total == 0] = 1.0
        return blended / total

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba_batch(x)[0]

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba_batch(X)
        idx = proba.argmax(axis=1)
        return np.asarray([self.labels[i] for i in idx], dtype="<U64")

    def predict(self, x: np.ndarray) -> tuple[str, float]:
        """Best label and its probability."""
        proba = self.predict_proba(x)
        best = int(proba.argmax())
        return self.labels[best], float(proba[best])

    def top_k(self, x: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        proba = self.predict_proba(x)
        order = np.argsort(proba)[::-1][:k]
        return [(self.labels[i], float(proba[i])) for i in order]

    # -- persistence ------------------------------------------------------

    def save(self, path: Path) -> Path:
        self._check_ready()
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": self.kind,
            "feature_dim": self.feature_dim,
            "feature_version": self.feature_version,
            "labels": self.labels,
            "sample_count": self._sample_count,
            "knn": self._knn,
            "knn_scaler": self._knn_scaler,
            "mlp": self._mlp,
            "saved_at": time.time(),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        joblib.dump(payload, tmp, compress=3)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path, settings: Settings | None = None) -> "SignClassifier":
        import joblib

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"no trained model at {path}")
        payload = joblib.load(path)

        version = int(payload.get("feature_version", 0))
        if version != FEATURE_VERSION:
            raise ValueError(
                f"{path.name} was trained with feature version {version}, this build uses "
                f"{FEATURE_VERSION}. Retrain with `python -m isl train`."
            )

        model = cls(payload["kind"], payload["feature_dim"], settings)
        model.labels = list(payload["labels"])
        model.feature_version = version
        model._knn = payload["knn"]
        model._knn_scaler = payload["knn_scaler"]
        model._mlp = payload["mlp"]
        model._sample_count = int(payload.get("sample_count", 0))
        model._fitted = True
        return model

    def describe(self) -> str:
        if not self._fitted:
            return f"{self.kind}: untrained"
        return (
            f"{self.kind}: {self.n_classes} classes, {self.n_samples} samples, "
            f"{'kNN+MLP' if self._mlp is not None else 'kNN only'}, dim {self.feature_dim}"
        )


def write_metadata(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing.update(payload)
    existing["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return path

"""Training and evaluation.

Deliberately honest about small data: with a stratified holdout it reports
per-class precision/recall and a confusion matrix, and it refuses to quote an
accuracy figure it cannot support. It also tells you which classes are starved
of samples, which is almost always the real reason a sign misfires.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import (
    DYNAMIC_MODEL,
    DYNAMIC_STORE,
    MODEL_META,
    REPORT_DIR,
    SETTINGS,
    STATIC_MODEL,
    STATIC_STORE,
    Settings,
    ensure_dirs,
)
from .dataset import SampleStore
from .features import FEATURE_DIM, FEATURE_VERSION, jitter, sequence_dim
from .model import SignClassifier, write_metadata

MIN_SAMPLES_PER_CLASS = 8


@dataclass
class TrainResult:
    kind: str
    trained: bool
    samples: int
    classes: int
    holdout_accuracy: float | None
    report: str
    model_path: Path | None
    warnings: list[str]
    # Structured copies of what ``report`` prints, for UIs (the web frontend).
    per_class: list[dict] = field(default_factory=list)
    confusions: list[dict] = field(default_factory=list)

    def format(self) -> str:
        if not self.trained:
            return f"[{self.kind}] skipped: {self.report}"
        acc = "n/a" if self.holdout_accuracy is None else f"{self.holdout_accuracy:.1%}"
        head = (
            f"[{self.kind}] {self.samples} samples / {self.classes} classes "
            f"-> holdout accuracy {acc}"
        )
        parts = [head, self.report]
        parts += [f"  ! {w}" for w in self.warnings]
        if self.model_path:
            parts.append(f"  saved: {self.model_path}")
        return "\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stratified_split(
    y: np.ndarray, test_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Indices for train/test, keeping at least one sample per class in train."""
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in np.unique(y):
        pool = np.flatnonzero(y == label)
        rng.shuffle(pool)
        n_test = int(round(len(pool) * test_fraction))
        n_test = min(n_test, len(pool) - 1)  # never empty a class from training
        if len(pool) < 4:
            n_test = 0
        test_idx.extend(pool[:n_test].tolist())
        train_idx.extend(pool[n_test:].tolist())
    return np.asarray(sorted(train_idx)), np.asarray(sorted(test_idx))


def _augment(X: np.ndarray, y: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Add jittered copies of the training split.

    Mirror augmentation happens at capture time (see ``ingest``/``enroll``)
    because it needs the raw landmarks; jitter is cheap enough to do here and
    keeps the on-disk store clean.
    """
    if settings.augment_jitter <= 0:
        return X, y
    rng = np.random.default_rng(settings.random_state)
    extra_X = [X]
    extra_y = [y]
    for _ in range(settings.augment_jitter):
        extra_X.append(
            np.stack([jitter(row, settings.jitter_sigma, rng) for row in X]).astype(np.float32)
        )
        extra_y.append(y)
    return np.concatenate(extra_X), np.concatenate(extra_y)


def _classification_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> str:
    lines = [f"  {'class':<16}{'prec':>7}{'rec':>7}{'f1':>7}{'n':>6}"]
    macro_f1: list[float] = []
    for label in labels:
        tp = int(((y_pred == label) & (y_true == label)).sum())
        fp = int(((y_pred == label) & (y_true != label)).sum())
        fn = int(((y_pred != label) & (y_true == label)).sum())
        support = tp + fn
        if support == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / support
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        macro_f1.append(f1)
        lines.append(f"  {label:<16}{prec:>7.2f}{rec:>7.2f}{f1:>7.2f}{support:>6}")
    if macro_f1:
        lines.append(f"  {'macro avg':<16}{'':>7}{'':>7}{sum(macro_f1)/len(macro_f1):>7.2f}")
    return "\n".join(lines)


def _per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> list[dict]:
    """The same numbers as :func:`_classification_report`, as data."""
    rows: list[dict] = []
    for label in labels:
        tp = int(((y_pred == label) & (y_true == label)).sum())
        fp = int(((y_pred == label) & (y_true != label)).sum())
        fn = int(((y_pred != label) & (y_true == label)).sum())
        support = tp + fn
        if support == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / support
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"label": label, "precision": prec, "recall": rec, "f1": f1, "support": support})
    return rows


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, top: int = 8) -> list[dict]:
    pairs: dict[tuple[str, str], int] = {}
    for t, p in zip(y_true, y_pred):
        if t != p:
            pairs[(str(t), str(p))] = pairs.get((str(t), str(p)), 0) + 1
    ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:top]
    return [{"actual": t, "predicted": p, "count": n} for (t, p), n in ranked]


def _confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray, top: int = 8) -> list[str]:
    pairs: dict[tuple[str, str], int] = {}
    for t, p in zip(y_true, y_pred):
        if t != p:
            pairs[(str(t), str(p))] = pairs.get((str(t), str(p)), 0) + 1
    ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:top]
    return [f"  {t} mistaken for {p}: {n}x" for (t, p), n in ranked]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_one(
    store_path: Path,
    model_path: Path,
    kind: str,
    feature_dim: int,
    settings: Settings | None = None,
) -> TrainResult:
    settings = settings or SETTINGS
    ensure_dirs()

    store = SampleStore.load(store_path, feature_dim, kind)
    if len(store) == 0:
        return TrainResult(kind, False, 0, 0, None, "no samples recorded yet", None, [])

    X, y = store.arrays()
    labels = sorted(set(y.tolist()))
    warnings: list[str] = []

    if len(labels) < 2:
        return TrainResult(
            kind, False, len(X), len(labels), None,
            f"only one class ({labels[0]}) - record at least one more before training",
            None, [],
        )

    thin = store.thin_labels(MIN_SAMPLES_PER_CLASS)
    if thin:
        warnings.append(
            f"{len(thin)} class(es) under {MIN_SAMPLES_PER_CLASS} samples: "
            + ", ".join(thin[:12])
            + (" ..." if len(thin) > 12 else "")
        )

    rng = np.random.default_rng(settings.random_state)
    train_idx, test_idx = _stratified_split(y, settings.test_split, rng)

    X_train, y_train = X[train_idx], y[train_idx]
    X_train, y_train = _augment(X_train, y_train, settings)

    model = SignClassifier(kind, feature_dim, settings)
    fit_report = model.fit(X_train, y_train)

    holdout_acc: float | None = None
    per_class: list[dict] = []
    confusion_rows: list[dict] = []
    report_lines = ["  " + fit_report.format().replace("\n", "\n  ")]

    if len(test_idx) >= max(4, len(labels)):
        y_pred = model.predict_batch(X[test_idx])
        y_true = y[test_idx]
        holdout_acc = float((y_pred == y_true).mean())
        per_class = _per_class_metrics(y_true, y_pred, labels)
        confusion_rows = _confusion_counts(y_true, y_pred)
        report_lines.append(_classification_report(y_true, y_pred, labels))
        confusions = _confusion_pairs(y_true, y_pred)
        if confusions:
            report_lines.append("  most common confusions:")
            report_lines.extend(confusions)
    else:
        warnings.append(
            "too few samples for a meaningful holdout - the accuracy above is on "
            "training data and will flatter the model"
        )

    model_path = Path(model_path)
    model.save(model_path)

    report_path = REPORT_DIR / f"{kind}_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return TrainResult(
        kind=kind,
        trained=True,
        samples=len(X),
        classes=len(labels),
        holdout_accuracy=holdout_acc,
        report="\n".join(report_lines),
        model_path=model_path,
        warnings=warnings,
        per_class=per_class,
        confusions=confusion_rows,
    )


def train_all(
    settings: Settings | None = None,
    *,
    static_store: Path | None = None,
    dynamic_store: Path | None = None,
    static_model: Path | None = None,
    dynamic_model: Path | None = None,
    meta_path: Path | None = None,
) -> list[TrainResult]:
    """Train both heads. The path keywords default to the project's data dir."""
    settings = settings or SETTINGS
    results = [
        train_one(
            static_store or STATIC_STORE, static_model or STATIC_MODEL,
            "static", FEATURE_DIM, settings,
        ),
        train_one(
            dynamic_store or DYNAMIC_STORE,
            dynamic_model or DYNAMIC_MODEL,
            "dynamic",
            sequence_dim(settings.sequence_keyframes),
            settings,
        ),
    ]

    meta = {
        "feature_version": FEATURE_VERSION,
        "static_feature_dim": FEATURE_DIM,
        "dynamic_feature_dim": sequence_dim(settings.sequence_keyframes),
        "sequence_keyframes": settings.sequence_keyframes,
        "heads": {
            r.kind: {
                "trained": r.trained,
                "samples": r.samples,
                "classes": r.classes,
                "holdout_accuracy": r.holdout_accuracy,
            }
            for r in results
        },
    }
    write_metadata(meta_path or MODEL_META, meta)
    return results


def load_metadata() -> dict:
    if not Path(MODEL_META).exists():
        return {}
    try:
        return json.loads(Path(MODEL_META).read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

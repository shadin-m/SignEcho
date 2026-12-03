"""Training from uploaded files.

Layout expected on disk - one folder per sign::

    data/raw/
      A/          img001.jpg  img002.jpg  ...
      B/          ...
      HELLO/      take01.mp4  take02.mp4   <- videos train the dynamic head
      __NOTHING__/ empty_room_001.jpg ...

A ``.zip`` with the same structure inside works too; it is extracted to a temp
directory first.

Images that MediaPipe cannot find a hand in are counted and reported rather
than silently dropped - a class with a 20% detection rate is a data problem,
and you want to know before you train on it.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import (
    DYNAMIC_STORE,
    SETTINGS,
    STATIC_STORE,
    Settings,
    ensure_dirs,
)
from .dataset import SampleStore
from .features import (
    FEATURE_DIM,
    mirror_frame,
    motion_features,
    sequence_dim,
    sequence_features,
    static_features,
)
from .labels import Kind, get
from .landmarks import HandLandmarker


@dataclass
class ClassReport:
    label: str
    files: int = 0
    accepted: int = 0
    no_hand: int = 0
    failed: int = 0
    samples: int = 0
    kind: str = "static"

    @property
    def detection_rate(self) -> float:
        usable = self.files - self.failed
        return self.accepted / usable if usable else 0.0


@dataclass
class IngestReport:
    classes: list[ClassReport] = field(default_factory=list)
    skipped_dirs: list[str] = field(default_factory=list)

    @property
    def total_samples(self) -> int:
        return sum(c.samples for c in self.classes)

    def format(self) -> str:
        if not self.classes:
            return "nothing ingested - check the folder layout (one sub-folder per sign)"
        lines = [f"  {'class':<16}{'files':>7}{'used':>7}{'no-hand':>9}{'samples':>9}{'rate':>7}"]
        for c in sorted(self.classes, key=lambda c: c.label):
            lines.append(
                f"  {c.label:<16}{c.files:>7}{c.accepted:>7}{c.no_hand:>9}"
                f"{c.samples:>9}{c.detection_rate:>6.0%}"
            )
        lines.append(f"  total new samples: {self.total_samples}")
        weak = [c.label for c in self.classes if c.files >= 5 and c.detection_rate < 0.5]
        if weak:
            lines.append(
                "  ! low detection rate for: " + ", ".join(weak)
                + "  (blurry, cropped, or hands too small in frame?)"
            )
        if self.skipped_dirs:
            lines.append("  skipped (no usable files): " + ", ".join(self.skipped_dirs))
        return "\n".join(lines)


# ---------------------------------------------------------------------------


def _iter_class_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _files_in(folder: Path, extensions: tuple[str, ...]) -> list[Path]:
    exts = {e.lower() for e in extensions}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _read_image(path: Path) -> np.ndarray | None:
    import cv2

    # imdecode handles unicode paths that cv2.imread chokes on.
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None


def extract_zip(archive: Path) -> Path:
    """Unpack an uploaded archive to a temporary folder and return its root."""
    archive = Path(archive)
    tmp = Path(tempfile.mkdtemp(prefix="isl_zip_"))
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            target = (tmp / member).resolve()
            if not str(target).startswith(str(tmp.resolve())):
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(tmp)
    # If the zip wrapped everything in a single folder, descend into it - but
    # only when that folder itself holds sub-folders. A lone folder full of
    # images is a sign's class folder (e.g. just ``C/``), not a wrapper.
    entries = [p for p in tmp.iterdir() if not p.name.startswith("__MACOSX")]
    if (
        len(entries) == 1
        and entries[0].is_dir()
        and any(child.is_dir() for child in entries[0].iterdir())
    ):
        return entries[0]
    return tmp


# ---------------------------------------------------------------------------
# Images -> static head
# ---------------------------------------------------------------------------


def ingest_images(
    root: Path,
    *,
    store: SampleStore | None = None,
    settings: Settings | None = None,
    landmarker: HandLandmarker | None = None,
    mirror: bool | None = None,
    only: set[str] | None = None,
    replace: bool = False,
    progress=None,
) -> tuple[SampleStore, IngestReport]:
    """Walk ``root``/<LABEL>/*.jpg and add every detectable hand pose."""
    settings = settings or SETTINGS
    ensure_dirs()
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist")

    mirror = settings.augment_mirror if mirror is None else mirror
    store = store or SampleStore.load(STATIC_STORE, FEATURE_DIM, "static")
    owns_landmarker = landmarker is None
    landmarker = landmarker or HandLandmarker(settings, static=True)
    report = IngestReport()

    try:
        for folder in _iter_class_dirs(root):
            label = folder.name
            if only and label not in only:
                continue
            files = _files_in(folder, settings.image_extensions)
            if not files:
                report.skipped_dirs.append(label)
                continue
            if replace:
                store.remove_label(label)

            entry = ClassReport(label=label, files=len(files), kind="static")
            for path in files:
                image = _read_image(path)
                if image is None:
                    entry.failed += 1
                    continue
                observation = landmarker.detect(image, 0)
                if not observation.any:
                    entry.no_hand += 1
                    continue
                entry.accepted += 1
                source = f"image:{path.relative_to(root)}"
                store.add(static_features(observation), label, source)
                entry.samples += 1
                if mirror:
                    store.add(
                        static_features(mirror_frame(observation)), label, f"mirror:{path.name}"
                    )
                    entry.samples += 1
                if progress:
                    progress(label, entry)
            report.classes.append(entry)
    finally:
        if owns_landmarker:
            landmarker.close()

    return store, report


# ---------------------------------------------------------------------------
# Videos -> dynamic head
# ---------------------------------------------------------------------------


def _video_tracks(
    path: Path,
    landmarker: HandLandmarker,
    settings: Settings,
    window: int,
    stride: int,
) -> list[np.ndarray]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return []
    frames: list[np.ndarray] = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            observation = landmarker.detect(frame, index * 33)
            frames.append(motion_features(observation))
            index += 1
    finally:
        capture.release()

    if len(frames) < 4:
        return []
    track = np.stack(frames)
    if len(track) <= window:
        return [track]
    return [track[i:i + window] for i in range(0, len(track) - window + 1, max(1, stride))]


def ingest_videos(
    root: Path,
    *,
    store: SampleStore | None = None,
    settings: Settings | None = None,
    landmarker: HandLandmarker | None = None,
    only: set[str] | None = None,
    replace: bool = False,
    stride: int = 4,
) -> tuple[SampleStore, IngestReport]:
    """Walk ``root``/<LABEL>/*.mp4 and add sliding windows as dynamic samples."""
    settings = settings or SETTINGS
    ensure_dirs()
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist")

    width = sequence_dim(settings.sequence_keyframes)
    store = store or SampleStore.load(DYNAMIC_STORE, width, "dynamic")
    owns_landmarker = landmarker is None
    # Videos are continuous, so tracking mode gives steadier landmarks.
    landmarker = landmarker or HandLandmarker(settings, static=False)
    report = IngestReport()

    try:
        for folder in _iter_class_dirs(root):
            label = folder.name
            if only and label not in only:
                continue
            files = _files_in(folder, settings.video_extensions)
            if not files:
                continue
            if replace:
                store.remove_label(label)

            entry = ClassReport(label=label, files=len(files), kind="dynamic")
            for path in files:
                tracks = _video_tracks(
                    path, landmarker, settings, settings.sequence_length, stride
                )
                if not tracks:
                    entry.no_hand += 1
                    continue
                entry.accepted += 1
                for track in tracks:
                    store.add(
                        sequence_features(track, settings.sequence_keyframes),
                        label,
                        f"video:{path.name}",
                    )
                    entry.samples += 1
            report.classes.append(entry)
    finally:
        if owns_landmarker:
            landmarker.close()

    return store, report


# ---------------------------------------------------------------------------


def ingest_path(
    path: Path,
    *,
    settings: Settings | None = None,
    mirror: bool | None = None,
    only: set[str] | None = None,
    replace: bool = False,
    static_store: Path | None = None,
    dynamic_store: Path | None = None,
    landmarker: HandLandmarker | None = None,
) -> dict[str, IngestReport]:
    """Ingest a folder or zip, routing images and videos to the right head.

    ``static_store`` / ``dynamic_store`` default to the project's data dir;
    ``landmarker`` lets callers (and tests) supply their own detector.
    """
    settings = settings or SETTINGS
    path = Path(path)
    temp_root: Path | None = None
    static_path = Path(static_store or STATIC_STORE)
    dynamic_path = Path(dynamic_store or DYNAMIC_STORE)

    if path.suffix.lower() == ".zip":
        temp_root = extract_zip(path)
        root = temp_root
    else:
        root = path

    results: dict[str, IngestReport] = {}
    try:
        has_images = any(_files_in(d, settings.image_extensions) for d in _iter_class_dirs(root))
        has_videos = any(_files_in(d, settings.video_extensions) for d in _iter_class_dirs(root))

        if has_images:
            store = SampleStore.load(static_path, FEATURE_DIM, "static")
            store, report = ingest_images(
                root, store=store, settings=settings, landmarker=landmarker,
                mirror=mirror, only=only, replace=replace,
            )
            store.save(static_path)
            results["static"] = report
        if has_videos:
            store = SampleStore.load(
                dynamic_path, sequence_dim(settings.sequence_keyframes), "dynamic"
            )
            store, report = ingest_videos(
                root, store=store, settings=settings, landmarker=landmarker,
                only=only, replace=replace,
            )
            store.save(dynamic_path)
            results["dynamic"] = report
        if not results:
            raise FileNotFoundError(
                f"no images or videos found under {root}. Expected one sub-folder per "
                "sign, e.g. data/raw/A/photo1.jpg"
            )
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root.parent if temp_root.parent.name.startswith("isl_zip_") else temp_root,
                          ignore_errors=True)
    return results


def suggested_kind(label: str) -> str:
    return "dynamic" if get(label).kind is Kind.DYNAMIC else "static"

"""``python -m isl doctor`` - find out what is broken before you need it working.

Checks every dependency the live app touches and prints a fix for each failure
rather than a stack trace.
"""

from __future__ import annotations

import importlib
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import (
    DYNAMIC_MODEL,
    DYNAMIC_STORE,
    HAND_TASK_FILE,
    MODEL_META,
    SETTINGS,
    STATIC_MODEL,
    STATIC_STORE,
    ensure_dirs,
)

OK, WARN, FAIL = "ok", "warn", "fail"
MARK = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[FAIL]"}


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""
    fix: str = ""

    def format(self) -> str:
        line = f"{MARK[self.status]} {self.name}"
        if self.detail:
            line += f": {self.detail}"
        if self.fix and self.status != OK:
            line += f"\n         -> {self.fix}"
        return line


def _version(module_name: str) -> str:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        raise ImportError(str(exc)) from exc
    return getattr(module, "__version__", "unknown")


def check_python() -> Check:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 9):
        return Check("python", FAIL, platform.python_version(), "this project needs Python 3.9+")
    return Check("python", OK, f"{platform.python_version()} on {platform.system()}")


def check_packages() -> list[Check]:
    out: list[Check] = []
    for name, pip_name in (
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("sklearn", "scikit-learn"),
        ("joblib", "joblib"),
        ("mediapipe", "mediapipe"),
    ):
        try:
            out.append(Check(name, OK, _version(name)))
        except ImportError as exc:
            out.append(Check(name, FAIL, str(exc)[:70], f"pip install {pip_name}"))
    return out


def check_backend() -> Check:
    from .landmarks import HandLandmarker, LandmarkBackendError

    try:
        landmarker = HandLandmarker(SETTINGS, static=True)
    except LandmarkBackendError as exc:
        return Check("hand backend", FAIL, str(exc).splitlines()[0],
                     "python -m isl doctor --fetch-model")
    except Exception as exc:  # noqa: BLE001
        return Check("hand backend", FAIL, f"{type(exc).__name__}: {exc}"[:90], "")
    backend = landmarker.backend
    landmarker.close()

    detail = f"using '{backend}'"
    if backend == "legacy":
        return Check(
            "hand backend", OK,
            detail + " (bundled model - you're on a mediapipe version old enough to "
            "still ship it; current pip installs usually don't)",
            "optional: python -m isl doctor --fetch-model switches you to the "
            "actively maintained Tasks API",
        )
    return Check("hand backend", OK, detail)


def check_camera() -> Check:
    try:
        import cv2
    except ImportError:
        return Check("camera", FAIL, "opencv not installed", "pip install opencv-python")

    # A missing camera makes OpenCV's native backends (V4L2, FFMPEG, ...) log
    # raw warnings straight to stderr before we ever get a return value -
    # silence just this probe so the clean [FAIL] line below isn't buried,
    # then restore whatever level was set so real capture issues elsewhere
    # (e.g. during `run`) are still reported normally.
    log_api = getattr(getattr(cv2, "utils", None), "logging", None)
    previous_level = log_api.getLogLevel() if log_api else None
    if log_api:
        log_api.setLogLevel(log_api.LOG_LEVEL_SILENT)
    try:
        capture = cv2.VideoCapture(SETTINGS.camera_index)
        opened = capture.isOpened()
        frame = None
        if opened:
            ok, frame = capture.read()
            if not ok:
                frame = None
        capture.release()
    finally:
        if log_api and previous_level is not None:
            log_api.setLogLevel(previous_level)

    if not opened:
        return Check(
            "camera", FAIL, f"index {SETTINGS.camera_index} would not open",
            "close other apps using the webcam, or try --camera 1 / --camera 2",
        )
    if frame is None:
        return Check("camera", WARN, "opened but returned no frame",
                     "check OS camera permissions for your terminal or IDE")
    h, w = frame.shape[:2]
    return Check("camera", OK, f"index {SETTINGS.camera_index} at {w}x{h}")


def check_data() -> list[Check]:
    from .dataset import SampleStore
    from .features import FEATURE_DIM, sequence_dim

    out: list[Check] = []
    for path, dim, kind in (
        (STATIC_STORE, FEATURE_DIM, "static"),
        (DYNAMIC_STORE, sequence_dim(SETTINGS.sequence_keyframes), "dynamic"),
    ):
        if not Path(path).exists():
            out.append(Check(
                f"{kind} store", WARN, "no samples yet",
                f"python -m isl enroll --labels {'A-Z,digits' if kind == 'static' else 'dynamic'}",
            ))
            continue
        try:
            store = SampleStore.load(path, dim, kind)
        except ValueError as exc:
            out.append(Check(f"{kind} store", FAIL, str(exc)[:90],
                             "python -m isl reset --stores, then re-import"))
            continue
        stats = store.stats()
        thin = store.thin_labels(8)
        status = WARN if thin else OK
        detail = f"{stats.total} samples, {len(stats.per_label)} signs"
        fix = ""
        if thin:
            detail += f"; {len(thin)} sign(s) under 8 samples"
            fix = "record more: python -m isl enroll --labels " + ",".join(thin[:5])
        out.append(Check(f"{kind} store", status, detail, fix))
    return out


def check_models() -> list[Check]:
    from .model import SignClassifier

    out: list[Check] = []
    for path, kind in ((STATIC_MODEL, "static"), (DYNAMIC_MODEL, "dynamic")):
        if not Path(path).exists():
            out.append(Check(f"{kind} model", WARN, "not trained", "python -m isl train"))
            continue
        try:
            model = SignClassifier.load(path, SETTINGS)
            out.append(Check(f"{kind} model", OK, model.describe()))
        except Exception as exc:  # noqa: BLE001
            out.append(Check(f"{kind} model", FAIL, str(exc)[:90], "python -m isl train"))
    return out


def run(fetch_model: bool = False) -> int:
    ensure_dirs()
    print("ISL sign recognition - environment check\n")

    if fetch_model:
        from .landmarks import fetch_task_model

        print(f"downloading {HAND_TASK_FILE.name} ...")
        try:
            path = fetch_task_model()
            print(f"  saved to {path}\n")
        except Exception as exc:  # noqa: BLE001
            print(f"  download failed: {exc}")
            print(f"  fetch it manually and place it at {HAND_TASK_FILE}\n")

    checks: list[Check] = [check_python()]
    checks += check_packages()
    if all(c.status != FAIL for c in checks):
        checks.append(check_backend())
        checks.append(check_camera())
        checks += check_data()
        checks += check_models()

    for check in checks:
        print(check.format())

    failures = sum(1 for c in checks if c.status == FAIL)
    warnings = sum(1 for c in checks if c.status == WARN)
    print()
    if failures:
        print(f"{failures} blocking problem(s). Fix those first.")
    elif warnings:
        print(f"Ready to use, with {warnings} thing(s) worth doing.")
    else:
        print("Everything checks out.")

    if Path(MODEL_META).exists():
        print(f"\nmodel metadata: {MODEL_META}")
    return 1 if failures else 0

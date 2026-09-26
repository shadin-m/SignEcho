"""Central configuration for the ISL recognition system.

Every tunable lives here. Values can be overridden at runtime by a JSON file
(``data/config.json``) or by CLI flags, so you never have to edit source code
to retune the recogniser.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field, fields
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

DATA_DIR = Path(os.environ.get("ISL_DATA_DIR", PROJECT_ROOT / "data"))
MODEL_DIR = DATA_DIR / "models"
STORE_DIR = DATA_DIR / "stores"
RAW_DIR = DATA_DIR / "raw"
EXPORT_DIR = DATA_DIR / "exports"
REPORT_DIR = DATA_DIR / "reports"

STATIC_STORE = STORE_DIR / "static.npz"
DYNAMIC_STORE = STORE_DIR / "dynamic.npz"

STATIC_MODEL = MODEL_DIR / "static_model.joblib"
DYNAMIC_MODEL = MODEL_DIR / "dynamic_model.joblib"
MODEL_META = MODEL_DIR / "metadata.json"

# MediaPipe Tasks bundle (optional; the legacy solution needs no file).
HAND_TASK_FILE = MODEL_DIR / "hand_landmarker.task"
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CONFIG_FILE = DATA_DIR / "config.json"


def ensure_dirs() -> None:
    """Create every directory the project writes to."""
    for d in (DATA_DIR, MODEL_DIR, STORE_DIR, RAW_DIR, EXPORT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


@dataclass
class Settings:
    """Runtime knobs. Defaults are tuned for a laptop webcam at ~640x480."""

    # ---- capture ----
    camera_index: int = 0
    frame_width: int = 960
    frame_height: int = 540
    mirror_preview: bool = True  # selfie view; handedness is corrected for this

    # ---- hand detection ----
    max_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_presence_confidence: float = 0.5

    # ---- sequence buffering (dynamic signs) ----
    sequence_length: int = 24  # frames held in the rolling buffer
    sequence_keyframes: int = 8  # frames the buffer is resampled to

    # ---- classification ----
    knn_neighbours: int = 5
    knn_blend: float = 0.35  # weight of the kNN head in the blended probability
    min_samples_for_mlp: int = 12  # below this, kNN carries the prediction alone
    mlp_hidden: tuple = (256, 128)
    mlp_max_iter: int = 600
    random_state: int = 17

    # ---- decoding into text ----
    static_confidence: float = 0.72
    dynamic_confidence: float = 0.80
    stable_frames: int = 8  # agreeing frames before a sign is committed
    commit_cooldown_s: float = 0.65  # dead time after a commit
    repeat_requires_break: bool = True  # must drop the sign before repeating it
    auto_space_after_s: float = 1.6  # hands away this long -> word break
    motion_threshold: float = 0.018  # above this, prefer the dynamic head

    # ---- training ----
    test_split: float = 0.2
    augment_mirror: bool = True  # also learn the left-handed mirror of each sample
    augment_jitter: int = 2  # extra noisy copies per sample (0 disables)
    jitter_sigma: float = 0.012

    # ---- ingestion ----
    image_extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    video_extensions: tuple = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    # ---- misc ----
    lexicon_path: str = ""  # optional word list for the autocorrect helper
    extra: dict = field(default_factory=dict)

    # -- persistence ------------------------------------------------------

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = Path(path) if path else CONFIG_FILE
        base = cls()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:  # pragma: no cover
                print(f"[config] ignoring unreadable {path}: {exc}")
                return base
            known = {f.name for f in fields(cls)}
            for key, value in raw.items():
                if key in known:
                    current = getattr(base, key)
                    if isinstance(current, tuple) and isinstance(value, list):
                        value = tuple(value)
                    setattr(base, key, value)
        return base

    def save(self, path: Path | None = None) -> Path:
        path = Path(path) if path else CONFIG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


SETTINGS = Settings.load()

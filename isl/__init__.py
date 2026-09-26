"""Real-time Indian Sign Language recognition.

Public API::

    from isl import Recognizer, SignClassifier, SampleStore
    from isl.features import static_features, sequence_features
    from isl.landmarks import HandLandmarker

Command line::

    python -m isl doctor
    python -m isl enroll --labels '__NOTHING__,A-Z,digits'
    python -m isl ingest data/raw
    python -m isl train
    python -m isl run
"""

from __future__ import annotations

__version__ = "1.0.0"

from .config import SETTINGS, Settings  # noqa: F401
from .dataset import SampleStore  # noqa: F401
from .decoder import SentenceBuilder, StabilityGate  # noqa: F401
from .features import FEATURE_DIM, sequence_dim, sequence_features, static_features  # noqa: F401
from .labels import ALL_LABELS, Group, Kind, Label  # noqa: F401
from .model import SignClassifier  # noqa: F401
from .recognizer import Prediction, Recognizer  # noqa: F401

__all__ = [
    "__version__",
    "ALL_LABELS",
    "FEATURE_DIM",
    "Group",
    "Kind",
    "Label",
    "Prediction",
    "Recognizer",
    "SETTINGS",
    "SampleStore",
    "SentenceBuilder",
    "Settings",
    "SignClassifier",
    "StabilityGate",
    "sequence_dim",
    "sequence_features",
    "static_features",
]

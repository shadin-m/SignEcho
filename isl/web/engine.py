"""Everything the web frontend can do, with no web framework in sight.

:class:`WebEngine` owns one hand landmarker and one :class:`~isl.recognizer.Recognizer`
and exposes plain-Python methods that return JSON-ready dicts. ``server.py``
is a thin Flask skin over it, which keeps this file testable with the same
synthetic-hand stub the rest of the test suite uses.

Concurrency rules (so the demo cannot corrupt its own data):

* one lock guards the recogniser and every store edit;
* long work (training, importing uploads, downloading the hand model) runs in
  a background *job* and the page polls it;
* only one job runs at a time, and nothing that edits the sample stores can run
  while a job or an enrollment session is active - the caller gets a clear 409
  instead of a half-written file.
"""

from __future__ import annotations

import platform
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from ..config import (
    DYNAMIC_MODEL,
    DYNAMIC_STORE,
    EXPORT_DIR,
    HAND_TASK_FILE,
    MODEL_META,
    REPORT_DIR,
    STATIC_MODEL,
    STATIC_STORE,
    Settings,
    ensure_dirs,
)
from ..dataset import SampleStore
from ..decoder import StabilityGate
from ..features import FEATURE_DIM, sequence_dim
from ..labels import ALL_LABELS, BY_NAME, expand, get
from ..landmarks import FrameObservation, HandLandmarker, LandmarkBackendError, MonotonicClock
from ..recognizer import Prediction, Recognizer
from .enrollment import EnrollItem, WebEnrollment

SAFE_LABEL = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
KINDS = ("static", "dynamic")
HEAD_MODES = ("auto", "static", "dynamic")

# Settings the page may change live: name -> (type, min, max).
TUNABLES: dict[str, tuple] = {
    "stable_frames": (int, 1, 30),
    "static_confidence": (float, 0.30, 0.99),
    "dynamic_confidence": (float, 0.30, 0.99),
    "commit_cooldown_s": (float, 0.0, 3.0),
    "auto_space_after_s": (float, 0.3, 6.0),
    "motion_threshold": (float, 0.002, 0.2),
    "repeat_requires_break": (bool,),
}


class EngineError(Exception):
    """An error the page should show to the user, with an HTTP status."""

    def __init__(self, message: str, status: int = 400, fix: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.fix = fix


@dataclass
class Paths:
    """Where the engine reads and writes. Defaults to the project's data dir."""

    static_store: Path = STATIC_STORE
    dynamic_store: Path = DYNAMIC_STORE
    static_model: Path = STATIC_MODEL
    dynamic_model: Path = DYNAMIC_MODEL
    meta: Path = MODEL_META
    export_dir: Path = EXPORT_DIR
    report_dir: Path = REPORT_DIR

    def store(self, kind: str) -> Path:
        return Path(self.dynamic_store if kind == "dynamic" else self.static_store)

    def model(self, kind: str) -> Path:
        return Path(self.dynamic_model if kind == "dynamic" else self.static_model)


@dataclass
class Job:
    id: str
    kind: str
    status: str = "running"  # running | done | error
    progress: str = ""
    result: dict | None = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def to_dict(self) -> dict:
        end = self.finished if self.finished is not None else time.time()
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "elapsed": round(end - self.started, 1),
        }


# ---------------------------------------------------------------------------
# Pure helpers (tested directly)
# ---------------------------------------------------------------------------


def canonical_label(name: str) -> str:
    """Map ``a`` -> ``A`` and ``hello`` -> ``HELLO`` when that names a known sign."""
    if name in BY_NAME:
        return name
    if name.upper() in BY_NAME:
        return name.upper()
    return name


def sanitize_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "file"
    return stem[-80:]


@dataclass
class Planned:
    index: int
    role: str  # "file" | "zip"
    label: str | None
    filename: str


def plan_upload(
    names: list[str],
    label: str | None,
    image_exts: tuple[str, ...],
    video_exts: tuple[str, ...],
) -> tuple[list[Planned], list[dict]]:
    """Decide where each uploaded file goes.

    ``names`` are the browser-reported names: a plain file name, or a relative
    path such as ``A/img01.jpg`` when a whole folder was picked. A file's label
    is its parent folder, unless ``label`` forces one for every file.
    """
    images = {e.lower() for e in image_exts}
    videos = {e.lower() for e in video_exts}
    forced = canonical_label(label.strip()) if label and label.strip() else None
    if forced is not None and not SAFE_LABEL.match(forced):
        raise EngineError(
            f"'{forced}' is not a valid sign name - use letters, digits, _ or - (max 40)."
        )

    planned: list[Planned] = []
    ignored: list[dict] = []
    for i, raw in enumerate(names):
        rel = str(raw or "").replace("\\", "/")
        parts = [p for p in rel.split("/") if p not in ("", ".", "..")]
        if not parts:
            ignored.append({"name": str(raw), "reason": "empty file name"})
            continue
        fname = parts[-1]
        ext = Path(fname).suffix.lower()
        if ext == ".zip":
            planned.append(Planned(i, "zip", None, fname))
            continue
        if ext not in images and ext not in videos:
            ignored.append({"name": rel, "reason": "unsupported file type"})
            continue
        lab = forced or (canonical_label(parts[-2]) if len(parts) >= 2 else None)
        if not lab:
            ignored.append({"name": rel, "reason": "no label - choose one or upload a folder"})
            continue
        if not SAFE_LABEL.match(lab):
            ignored.append({"name": rel, "reason": f"invalid sign name '{lab}'"})
            continue
        planned.append(Planned(i, "file", lab, fname))
    return planned, ignored


def _hands_json(observation: FrameObservation) -> list[dict]:
    """Landmarks as 0..1 coordinates of the (possibly mirrored) frame.

    Points are stored aspect-corrected (x scaled by width/height); the page
    wants plain fractions of the image, so undo that scaling.
    """
    aspect = observation.aspect or 1.0
    out = []
    for slot, hand in (("right", observation.right), ("left", observation.left)):
        if hand is None:
            continue
        out.append({
            "slot": slot,
            "handedness": hand.handedness,
            "score": round(float(hand.score), 3),
            "points": [
                [round(float(x) / aspect, 4), round(float(y), 4)]
                for x, y, _ in hand.points
            ],
        })
    return out


def _label_info(name: str) -> dict:
    lab = get(name)
    return {
        "name": lab.name,
        "group": lab.group.value,
        "kind": lab.kind.value,
        "hands": lab.hands,
        "hint": lab.hint,
        "output": lab.output,
        "known": lab.name in BY_NAME,
    }


# ---------------------------------------------------------------------------


class WebEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        paths: Paths | None = None,
        landmarker_factory: Callable[[], object] | None = None,
        ingest_landmarker_factory: Callable[[], object] | None = None,
    ) -> None:
        self.settings = settings or Settings.load()
        self.paths = paths or Paths()
        self._landmarker_factory = landmarker_factory
        self._ingest_landmarker_factory = ingest_landmarker_factory

        self._lock = threading.RLock()
        self._rec: Recognizer | None = None
        self._loaded: dict[str, object | None] = {"static": None, "dynamic": None}
        self.head_mode = "auto"
        self._clock = MonotonicClock()

        self._enroll: WebEnrollment | None = None
        self._jobs: dict[str, Job] = {}
        self._current_job: Job | None = None

        ensure_dirs()

    # -- infrastructure ---------------------------------------------------

    def close(self) -> None:
        with self._lock:
            if self._rec is not None:
                try:
                    self._rec.close()
                finally:
                    self._rec = None

    def _next_ts(self) -> int:
        """Strictly increasing millisecond clock (MediaPipe VIDEO mode requires it)."""
        return self._clock.now_ms()

    def _make_landmarker(self):
        if self._landmarker_factory is not None:
            return self._landmarker_factory()
        return HandLandmarker(
            self.settings, static=False, preview_is_mirrored=self.settings.mirror_preview
        )

    def _ensure_recognizer(self) -> Recognizer:
        if self._rec is not None:
            return self._rec
        try:
            landmarker = self._make_landmarker()
        except LandmarkBackendError as exc:
            raise EngineError(
                str(exc).splitlines()[0],
                status=503,
                fix="Download the hand model: System tab > Download hand model "
                    "(or run: python -m isl doctor --fetch-model)",
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise EngineError(f"{type(exc).__name__}: {exc}", status=500) from exc

        rec = Recognizer(
            self.settings,
            landmarker=landmarker,
            static_model=self.paths.static_model,
            dynamic_model=self.paths.dynamic_model,
            mirror_preview=self.settings.mirror_preview,
            require_model=False,
        )
        self._rec = rec
        self._loaded = {"static": rec.static_model, "dynamic": rec.dynamic_model}
        self._apply_head_mode()
        return rec

    def _apply_head_mode(self) -> None:
        rec = self._rec
        if rec is None:
            return
        rec.static_model = self._loaded["static"] if self.head_mode in ("auto", "static") else None
        rec.dynamic_model = self._loaded["dynamic"] if self.head_mode in ("auto", "dynamic") else None
        rec.gate.reset()

    def _reload_models(self) -> None:
        """Pick up models trained or deleted since the recogniser started."""
        rec = self._rec
        if rec is None:
            return
        self._loaded = {
            "static": rec._maybe_load(self.paths.static_model),
            "dynamic": rec._maybe_load(self.paths.dynamic_model),
        }
        self._apply_head_mode()

    def decode(self, data: bytes) -> np.ndarray:
        import cv2

        if not data:
            raise EngineError("empty frame")
        if len(data) > 8 * 1024 * 1024:
            raise EngineError("frame too large", status=413)
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise EngineError("could not decode image")
        return frame

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        if self.settings.mirror_preview:
            import cv2

            return cv2.flip(frame, 1)
        return frame

    # -- busy state -------------------------------------------------------

    def _job_running(self) -> bool:
        return self._current_job is not None and self._current_job.status == "running"

    def _require_idle(self, what: str) -> None:
        if self._enroll is not None and self._enroll.active:
            raise EngineError(
                f"Finish or stop the enrollment session before {what}.", status=409
            )
        if self._job_running():
            raise EngineError(
                f"A {self._current_job.kind} job is still running - wait for it to finish "
                f"before {what}.", status=409,
            )

    def _start_job(self, kind: str, work: Callable[[Job], dict]) -> Job:
        with self._lock:
            self._require_idle(f"starting {kind}")
            job = Job(id=uuid.uuid4().hex[:10], kind=kind)
            self._jobs[job.id] = job
            self._current_job = job
            # keep the dict from growing without bound
            for old in sorted(self._jobs.values(), key=lambda j: j.started)[:-20]:
                self._jobs.pop(old.id, None)

        def runner() -> None:
            try:
                result = work(job)
                with self._lock:
                    job.result = result
                    job.status = "done"
            except EngineError as exc:
                with self._lock:
                    job.error = exc.message
                    job.status = "error"
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.status = "error"
            finally:
                with self._lock:
                    job.finished = time.time()

        threading.Thread(target=runner, name=f"isl-{kind}", daemon=True).start()
        return job

    def job(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise EngineError("unknown job", status=404)
            return job.to_dict()

    # -- status -----------------------------------------------------------

    def _read_meta(self) -> dict:
        import json

        try:
            return json.loads(Path(self.paths.meta).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def tunables(self) -> dict:
        return {name: getattr(self.settings, name) for name in TUNABLES}

    def status(self) -> dict:
        meta = self._read_meta()
        heads = (meta.get("heads") or {})
        models = {}
        for kind in KINDS:
            info = heads.get(kind) or {}
            models[kind] = {
                "exists": Path(self.paths.model(kind)).exists(),
                "classes": info.get("classes"),
                "samples": info.get("samples"),
                "holdout_accuracy": info.get("holdout_accuracy"),
            }
        with self._lock:
            enrolling = bool(self._enroll is not None and self._enroll.active)
            job = self._current_job.to_dict() if self._job_running() else None
            backend = getattr(getattr(self._rec, "landmarker", None), "backend", None)
        return {
            "version": __version__,
            "hand_model": Path(HAND_TASK_FILE).exists(),
            "backend": backend,
            "mirror_preview": bool(self.settings.mirror_preview),
            "head": self.head_mode,
            "models": models,
            "updated_at": meta.get("updated_at"),
            "enrolling": enrolling,
            "job": job,
            "settings": self.tunables(),
            "sequence_length": self.settings.sequence_length,
        }

    # -- labels -----------------------------------------------------------

    def _load_store(self, kind: str) -> SampleStore:
        dim = sequence_dim(self.settings.sequence_keyframes) if kind == "dynamic" else FEATURE_DIM
        try:
            return SampleStore.load(self.paths.store(kind), dim, kind)
        except ValueError as exc:
            raise EngineError(
                str(exc), status=409,
                fix="The stored samples use an older feature layout. Reset the stores in the Data tab.",
            ) from exc

    def _counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for kind in KINDS:
            try:
                out[kind] = self._load_store(kind).stats().per_label
            except EngineError:
                out[kind] = {}
        return out

    def labels(self) -> dict:
        with self._lock:
            counts = self._counts()
        inventory = []
        for lab in ALL_LABELS:
            info = _label_info(lab.name)
            info["samples"] = counts[lab.kind.value].get(lab.name, 0)
            inventory.append(info)
        known = set(BY_NAME)
        custom = []
        for kind in KINDS:
            for name, n in sorted(counts[kind].items()):
                if name not in known:
                    custom.append({"name": name, "kind": kind, "samples": n})
        return {"inventory": inventory, "custom": custom}

    def expand_spec(self, spec: str) -> list[dict]:
        names = expand(spec or "")
        if len(names) > 300:
            raise EngineError("that selects more than 300 signs")
        bad = [n for n in names if not SAFE_LABEL.match(n)]
        if bad:
            raise EngineError(f"invalid sign name: {bad[0]}")
        return [_label_info(n) for n in names]

    # -- live recognition ---------------------------------------------------

    def recognize(self, frame: np.ndarray) -> dict:
        with self._lock:
            rec = self._ensure_recognizer()
            frame = self._prepare(frame)
            prediction = rec.process(frame, time.time(), self._next_ts())
            return self._prediction_json(rec, prediction)

    def _prediction_json(self, rec: Recognizer, p: Prediction) -> dict:
        commit = None
        if p.commit is not None:
            lab = get(p.commit.label)
            commit = {
                "label": p.commit.label,
                "output": lab.output,
                "confidence": round(float(p.commit.confidence), 3),
                "source": p.commit.source,
            }
        return {
            "ready": rec.ready,
            "hands": _hands_json(p.observation),
            "label": p.label,
            "confidence": round(float(p.confidence), 3),
            "source": p.source,
            "top": [{"label": l, "p": round(float(c), 3)} for l, c in p.top],
            "motion": round(float(p.motion), 4),
            "moving": bool(p.motion >= self.settings.motion_threshold),
            "gate": round(float(p.gate_progress), 3),
            "commit": commit,
            "text": rec.sentence.display,
            "heads": {k: v is not None for k, v in self._loaded.items()},
        }

    def sentence_action(self, action: str) -> dict:
        if action not in ("space", "backspace", "clear", "undo"):
            raise EngineError(f"unknown action '{action}'", status=404)
        with self._lock:
            rec = self._rec
            if rec is None:
                return {"text": "", "changed": False}
            s = rec.sentence
            before = s.text
            if action == "space":
                s.space()
            elif action == "backspace":
                s.backspace()
            elif action == "clear":
                s.clear()
            else:
                s.undo()
            return {"text": s.text, "changed": s.text != before}

    def set_head(self, mode: str) -> dict:
        if mode not in HEAD_MODES:
            raise EngineError(f"head must be one of {', '.join(HEAD_MODES)}")
        with self._lock:
            self.head_mode = mode
            self._apply_head_mode()
        return {"head": mode}

    def update_settings(self, values: dict, save: bool = False) -> dict:
        if not isinstance(values, dict) or not values:
            raise EngineError("no settings supplied")
        clean: dict[str, object] = {}
        for key, raw in values.items():
            spec = TUNABLES.get(key)
            if spec is None:
                raise EngineError(f"'{key}' cannot be changed here")
            kind = spec[0]
            try:
                if kind is bool:
                    if not isinstance(raw, bool):
                        raise ValueError
                    value = raw
                elif kind is int:
                    value = int(raw)
                else:
                    value = float(raw)
            except (TypeError, ValueError):
                raise EngineError(f"'{key}' has an invalid value") from None
            if kind is not bool and not (spec[1] <= value <= spec[2]):
                raise EngineError(f"'{key}' must be between {spec[1]} and {spec[2]}")
            clean[key] = value

        with self._lock:
            for key, value in clean.items():
                setattr(self.settings, key, value)
            rec = self._rec
            if rec is not None:
                rec.gate = StabilityGate(
                    stable_frames=self.settings.stable_frames,
                    min_confidence=self.settings.static_confidence,
                    cooldown_s=self.settings.commit_cooldown_s,
                    repeat_requires_break=self.settings.repeat_requires_break,
                )
                rec.sentence.auto_space_after_s = self.settings.auto_space_after_s
            saved = None
            if save:
                saved = str(self.settings.save())
        return {"settings": self.tunables(), "saved_to": saved}

    # -- enrollment -------------------------------------------------------

    def enroll_start(
        self,
        labels: list[str],
        *,
        kinds: dict | None = None,
        samples: int = 40,
        takes: int = 8,
        replace: bool = False,
        countdown: float = 3.0,
        mirror: bool | None = None,
    ) -> dict:
        names: list[str] = []
        for raw in labels or []:
            name = canonical_label(str(raw).strip())
            if not SAFE_LABEL.match(name):
                raise EngineError(
                    f"'{raw}' is not a valid sign name - use letters, digits, _ or - (max 40)."
                )
            if name not in names:
                names.append(name)
        if not names:
            raise EngineError("choose at least one sign to record")
        if len(names) > 300:
            raise EngineError("too many signs in one session (max 300)")

        try:
            samples = int(samples)
            takes = int(takes)
            countdown = float(countdown)
        except (TypeError, ValueError):
            raise EngineError("samples, takes and countdown must be numbers") from None
        if not (1 <= samples <= 500):
            raise EngineError("samples per static sign must be between 1 and 500")
        if not (1 <= takes <= 60):
            raise EngineError("takes per dynamic sign must be between 1 and 60")
        if not (0 <= countdown <= 10):
            raise EngineError("countdown must be between 0 and 10 seconds")

        kinds = kinds or {}
        items: list[EnrollItem] = []
        for name in names:
            if name in BY_NAME:
                kind = BY_NAME[name].kind.value
                hint = BY_NAME[name].hint
            else:
                kind = kinds.get(name, "static")
                if kind not in KINDS:
                    raise EngineError(f"kind for '{name}' must be static or dynamic")
                hint = "Custom sign - perform it the same way every time."
            items.append(EnrollItem(name, kind, hint or "Perform the sign."))

        with self._lock:
            self._require_idle("starting a new enrollment")
            static_store = self._load_store("static")
            dynamic_store = self._load_store("dynamic")
            self._enroll = WebEnrollment(
                items,
                settings=self.settings,
                static_store=static_store,
                dynamic_store=dynamic_store,
                static_path=self.paths.static_store,
                dynamic_path=self.paths.dynamic_store,
                samples=samples,
                takes=takes,
                replace=bool(replace),
                countdown_s=countdown,
                mirror=mirror,
                now=time.time(),
            )
            return self._enroll.state(time.time())

    def enroll_frame(self, frame: np.ndarray) -> dict:
        with self._lock:
            session = self._enroll
            if session is None or not session.active:
                raise EngineError("no enrollment session is running", status=409)
            rec = self._ensure_recognizer()
            frame = self._prepare(frame)
            observation = rec.observe(frame, self._next_ts())
            now = time.time()
            session.feed(observation, now)
            if session.finished:
                session.persist()
            return {"enroll": session.state(now), "hands": _hands_json(observation)}

    def enroll_control(self, action: str) -> dict:
        with self._lock:
            session = self._enroll
            if session is None or not session.active:
                raise EngineError("no enrollment session is running", status=409)
            now = time.time()
            if action == "skip":
                session.skip(now)
            elif action == "redo":
                session.redo(now)
            elif action == "stop":
                session.stop()
            else:
                raise EngineError(f"unknown action '{action}'", status=404)
            if session.finished:
                session.persist()
            return session.state(now)

    def enroll_state(self) -> dict:
        with self._lock:
            if self._enroll is None:
                return {"active": False, "finished": False, "session": False}
            state = self._enroll.state(time.time())
            state["session"] = True
            return state

    # -- uploads ----------------------------------------------------------

    def start_ingest(
        self,
        entries: list[tuple[str, Callable[[Path], None]]],
        *,
        label: str | None = None,
        replace: bool = False,
        mirror: bool = True,
        train_after: bool = False,
    ) -> dict:
        """Stage uploaded files on disk and import them in a background job.

        ``entries`` is ``[(browser_name, save_fn)]`` where ``save_fn(path)``
        writes that upload to ``path`` (a Flask ``FileStorage.save``).
        """
        from ..ingest import ingest_path

        with self._lock:
            self._require_idle("importing files")

        planned, ignored = plan_upload(
            [name for name, _ in entries],
            label,
            self.settings.image_extensions,
            self.settings.video_extensions,
        )
        if not planned:
            hint = ignored[0]["reason"] if ignored else "nothing was uploaded"
            raise EngineError(f"No usable files in that upload ({hint}).")

        stage = Path(tempfile.mkdtemp(prefix="isl_upload_"))
        root = stage / "folders"
        zips: list[Path] = []
        try:
            for item in planned:
                safe = f"{item.index:05d}_{sanitize_filename(item.filename)}"
                if item.role == "zip":
                    target = stage / safe
                    zips.append(target)
                else:
                    folder = root / item.label
                    folder.mkdir(parents=True, exist_ok=True)
                    target = folder / safe
                entries[item.index][1](target)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise

        n_files = sum(1 for p in planned if p.role == "file")
        labels_seen = sorted({p.label for p in planned if p.label})

        def work(job: Job) -> dict:
            sources: list[tuple[str, Path]] = []
            if root.exists():
                sources.append(("uploaded files", root))
            sources += [(z.name.split("_", 1)[-1], z) for z in zips]

            reports: list[dict] = []
            errors: list[str] = []
            total = 0
            first = True
            try:
                for idx, (name, path) in enumerate(sources, 1):
                    job.progress = f"importing {name} ({idx}/{len(sources)})"
                    lm = self._ingest_landmarker_factory() if self._ingest_landmarker_factory else None
                    try:
                        results = ingest_path(
                            path,
                            settings=self.settings,
                            mirror=mirror,
                            replace=replace and first,
                            static_store=self.paths.static_store,
                            dynamic_store=self.paths.dynamic_store,
                            landmarker=lm,
                        )
                    except (FileNotFoundError, ValueError, OSError) as exc:
                        errors.append(f"{name}: {exc}")
                        continue
                    except Exception as exc:  # noqa: BLE001 - e.g. a corrupt zip
                        errors.append(f"{name}: {type(exc).__name__}: {exc}")
                        continue
                    first = False
                    for kind, report in results.items():
                        total += report.total_samples
                        reports.append({
                            "source": name,
                            "kind": kind,
                            "classes": [
                                {**asdict(c), "detection_rate": c.detection_rate}
                                for c in sorted(report.classes, key=lambda c: c.label)
                            ],
                            "skipped_dirs": list(report.skipped_dirs),
                            "total_samples": report.total_samples,
                            "weak": [
                                c.label for c in report.classes
                                if c.files >= 5 and c.detection_rate < 0.5
                            ],
                        })
            finally:
                shutil.rmtree(stage, ignore_errors=True)

            if not reports:
                raise EngineError("; ".join(errors) or "nothing could be imported")

            out = {
                "reports": reports,
                "errors": errors,
                "ignored": ignored,
                "total_samples": total,
                "files": n_files,
                "labels": labels_seen,
                "trained": None,
            }
            if train_after and total:
                job.progress = "training"
                out["trained"] = self._train_and_reload()
            return out

        try:
            job = self._start_job("ingest", work)
        except EngineError:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return job.to_dict()

    # -- training ---------------------------------------------------------

    def _train_and_reload(self) -> list[dict]:
        from ..train import train_all

        results = train_all(
            self.settings,
            static_store=self.paths.static_store,
            dynamic_store=self.paths.dynamic_store,
            static_model=self.paths.static_model,
            dynamic_model=self.paths.dynamic_model,
            meta_path=self.paths.meta,
        )
        with self._lock:
            self._reload_models()
        return [self._train_json(r) for r in results]

    @staticmethod
    def _train_json(r) -> dict:
        return {
            "kind": r.kind,
            "trained": bool(r.trained),
            "samples": int(r.samples),
            "classes": int(r.classes),
            "holdout_accuracy": r.holdout_accuracy,
            "report": r.report,
            "warnings": list(r.warnings),
            "per_class": r.per_class,
            "confusions": r.confusions,
            "model_path": str(r.model_path) if r.model_path else None,
        }

    def start_train(self) -> dict:
        def work(job: Job) -> dict:
            job.progress = "fitting models"
            results = self._train_and_reload()
            if not any(r["trained"] for r in results):
                reasons = "; ".join(f"{r['kind']}: {r['report']}" for r in results)
                raise EngineError(f"Nothing could be trained - {reasons}")
            return {"results": results}

        return self._start_job("train", work).to_dict()

    # -- data manager -----------------------------------------------------

    def data(self) -> dict:
        with self._lock:
            heads = {}
            for kind in KINDS:
                try:
                    store = self._load_store(kind)
                    stats = store.stats()
                    heads[kind] = {
                        "total": stats.total,
                        "classes": len(stats.per_label),
                        "per_label": dict(sorted(stats.per_label.items())),
                        "per_source": stats.per_source,
                        "feature_dim": stats.feature_dim,
                        "thin": store.thin_labels(8),
                        "error": None,
                    }
                except EngineError as exc:
                    heads[kind] = {
                        "total": 0, "classes": 0, "per_label": {}, "per_source": {},
                        "feature_dim": 0, "thin": [], "error": exc.message,
                    }
        reports = {}
        for kind in KINDS:
            path = Path(self.paths.report_dir) / f"{kind}_report.txt"
            try:
                reports[kind] = path.read_text(encoding="utf-8")
            except OSError:
                reports[kind] = ""
        meta = self._read_meta()
        return {
            "heads": heads,
            "models": self.status()["models"],
            "updated_at": meta.get("updated_at"),
            "reports": reports,
        }

    def _check_kind(self, kind: str) -> str:
        if kind not in KINDS:
            raise EngineError("kind must be 'static' or 'dynamic'")
        return kind

    def delete_label(self, kind: str, label: str) -> dict:
        self._check_kind(kind)
        with self._lock:
            self._require_idle("deleting samples")
            store = self._load_store(kind)
            removed = store.remove_label(str(label))
            if removed:
                store.save(self.paths.store(kind))
        return {"removed": removed}

    def delete_last(self, kind: str, label: str, n: int) -> dict:
        self._check_kind(kind)
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise EngineError("n must be a number") from None
        if not (1 <= n <= 100000):
            raise EngineError("n must be at least 1")
        with self._lock:
            self._require_idle("deleting samples")
            store = self._load_store(kind)
            removed = store.remove_last(str(label), n)
            if removed:
                store.save(self.paths.store(kind))
        return {"removed": removed}

    def delete_source(self, kind: str, prefix: str) -> dict:
        self._check_kind(kind)
        prefix = str(prefix or "").strip()
        if not prefix:
            raise EngineError("choose which source to delete")
        with self._lock:
            self._require_idle("deleting samples")
            store = self._load_store(kind)
            removed = store.remove_source_prefix(prefix)
            if removed:
                store.save(self.paths.store(kind))
        return {"removed": removed}

    def reset(self, stores: bool, models: bool) -> dict:
        if not (stores or models):
            raise EngineError("choose what to delete")
        targets: list[Path] = []
        if stores:
            targets += [Path(self.paths.static_store), Path(self.paths.dynamic_store)]
        if models:
            targets += [
                Path(self.paths.static_model), Path(self.paths.dynamic_model), Path(self.paths.meta),
            ]
        with self._lock:
            self._require_idle("resetting")
            deleted = 0
            for path in targets:
                if path.exists():
                    path.unlink()
                    deleted += 1
            if models:
                for kind in KINDS:
                    rp = Path(self.paths.report_dir) / f"{kind}_report.txt"
                    if rp.exists():
                        rp.unlink()
                self._reload_models()
        return {"deleted": deleted}

    def export_csv(self, kind: str) -> Path:
        self._check_kind(kind)
        with self._lock:
            store = self._load_store(kind)
            if not len(store):
                raise EngineError(f"No {kind} samples to export yet.", status=404)
            out = Path(self.paths.export_dir)
            out.mkdir(parents=True, exist_ok=True)
            return store.export_csv(out / f"{kind}_samples.csv")

    # -- diagnostics ------------------------------------------------------

    def doctor(self) -> dict:
        from .. import doctor as dr

        checks = [dr.check_python()] + dr.check_packages()
        if all(c.status != dr.FAIL for c in checks):
            checks.append(dr.check_backend())
            checks += dr.check_data()
            checks += dr.check_models()
        items = [asdict(c) for c in checks]
        return {
            "checks": items,
            "failures": sum(1 for c in checks if c.status == dr.FAIL),
            "warnings": sum(1 for c in checks if c.status == dr.WARN),
        }

    def system(self) -> dict:
        import importlib
        from importlib import metadata

        # module name -> candidate distribution names (OpenCV ships under several)
        dists = {
            "numpy": ("numpy",),
            "cv2": ("opencv-python", "opencv-python-headless", "opencv-contrib-python"),
            "sklearn": ("scikit-learn",),
            "joblib": ("joblib",),
            "mediapipe": ("mediapipe",),
            "flask": ("flask",),
        }
        versions: dict[str, str] = {}
        for mod, names in dists.items():
            version = None
            for dist in names:
                try:
                    version = metadata.version(dist)
                    break
                except metadata.PackageNotFoundError:
                    continue
            if version is None:
                try:
                    importlib.import_module(mod)
                    version = "installed"
                except Exception:  # noqa: BLE001
                    version = "not installed"
            versions[mod] = version
        return {
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": versions,
            "hand_model": {"path": str(HAND_TASK_FILE), "exists": Path(HAND_TASK_FILE).exists()},
            "paths": {
                "static_store": str(self.paths.static_store),
                "dynamic_store": str(self.paths.dynamic_store),
                "static_model": str(self.paths.static_model),
                "dynamic_model": str(self.paths.dynamic_model),
                "exports": str(self.paths.export_dir),
            },
        }

    def start_fetch_model(self) -> dict:
        from ..landmarks import fetch_task_model

        def work(job: Job) -> dict:
            job.progress = "downloading the MediaPipe hand model"
            try:
                path = fetch_task_model()
            except Exception as exc:  # noqa: BLE001
                raise EngineError(
                    f"Download failed: {exc}. Check your internet connection, or download "
                    f"the file manually and save it as {HAND_TASK_FILE}"
                ) from exc
            return {"path": str(path)}

        return self._start_job("fetch-model", work).to_dict()

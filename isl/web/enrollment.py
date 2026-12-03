"""Browser-driven enrollment.

The command-line wizard (:mod:`isl.enroll`) owns the camera and an OpenCV
window. In the browser the camera lives in the page, so this class inverts
the control: the page streams frames to the server, the server feeds each
detected hand observation to :meth:`WebEnrollment.feed`, and the page just
renders whatever :meth:`state` says (countdown, hold/perform, progress).

The recording rules are deliberately identical to the CLI wizard so samples
recorded in the browser and at the terminal are interchangeable:

* static signs: one sample per frame while hands are visible (``__NOTHING__``
  records with no hands), plus a mirrored copy when mirror augmentation is on;
* dynamic signs: one sample per ``sequence_length`` frames of motion, with a
  short gap between takes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Settings
from ..dataset import SampleStore
from ..features import (
    mirror_frame,
    motion_features,
    sequence_features,
    static_features,
)
from ..landmarks import FrameObservation

NOTHING = "__NOTHING__"
GAP_SECONDS = 1.2
DONE_SECONDS = 0.8


@dataclass
class EnrollItem:
    name: str
    kind: str  # "static" | "dynamic"
    hint: str = ""

    @property
    def dynamic(self) -> bool:
        return self.kind == "dynamic"


class WebEnrollment:
    """A guided recording session, advanced one frame at a time."""

    def __init__(
        self,
        items: list[EnrollItem],
        *,
        settings: Settings,
        static_store: SampleStore,
        dynamic_store: SampleStore,
        static_path: Path,
        dynamic_path: Path,
        samples: int = 40,
        takes: int = 8,
        replace: bool = False,
        countdown_s: float = 3.0,
        mirror: bool | None = None,
        now: float = 0.0,
    ) -> None:
        if not items:
            raise ValueError("nothing to enroll")
        self.items = items
        self.settings = settings
        self.static_store = static_store
        self.dynamic_store = dynamic_store
        self.static_path = Path(static_path)
        self.dynamic_path = Path(dynamic_path)
        self.samples = max(1, int(samples))
        self.takes = max(1, int(takes))
        self.replace = bool(replace)
        self.countdown_s = max(0.0, float(countdown_s))
        self.mirror = settings.augment_mirror if mirror is None else bool(mirror)

        self.recorded: dict[str, int] = {}
        self.skipped: list[str] = []
        self.status: list[str] = ["pending"] * len(items)
        self.aborted = False
        self.finished = False
        self.toast = ""

        self.index = 0
        self.phase = "ready"
        self.phase_started = now
        self.collected = 0
        self.rows = 0  # store rows added for the current label (mirroring adds 2 per take)
        self.track: list[np.ndarray] = []
        self._begin(0, now)

    # -- helpers ----------------------------------------------------------

    @property
    def active(self) -> bool:
        return not self.finished

    @property
    def item(self) -> EnrollItem:
        return self.items[min(self.index, len(self.items) - 1)]

    @property
    def target(self) -> int:
        return self.takes if self.item.dynamic else self.samples

    def _store_for(self, item: EnrollItem) -> SampleStore:
        return self.dynamic_store if item.dynamic else self.static_store

    def _begin(self, index: int, now: float) -> None:
        self.index = index
        self.phase = "ready"
        self.phase_started = now
        self.collected = 0
        self.rows = 0
        self.track = []
        self.toast = ""
        self.status[index] = "current"
        if self.replace:
            self._store_for(self.items[index]).remove_label(self.items[index].name)

    def _advance(self, now: float) -> None:
        self.persist()
        nxt = self.index + 1
        if nxt >= len(self.items):
            self.finished = True
            self.toast = "all signs recorded"
            return
        self._begin(nxt, now)

    def persist(self) -> None:
        if self.static_store.dirty:
            self.static_store.save(self.static_path)
        if self.dynamic_store.dirty:
            self.dynamic_store.save(self.dynamic_path)

    # -- storage ----------------------------------------------------------

    def _store_static(self, name: str, observation: FrameObservation) -> None:
        added = 1
        self.static_store.add(static_features(observation), name, "webcam")
        if self.mirror and observation.any:
            self.static_store.add(static_features(mirror_frame(observation)), name, "mirror")
            added += 1
        self.rows += added
        self.recorded[name] = self.recorded.get(name, 0) + added

    def _store_dynamic(self, name: str) -> None:
        arr = np.stack(self.track)
        self.dynamic_store.add(
            sequence_features(arr, self.settings.sequence_keyframes), name, "webcam"
        )
        self.rows += 1
        self.recorded[name] = self.recorded.get(name, 0) + 1

    # -- per frame --------------------------------------------------------

    def feed(self, observation: FrameObservation, now: float) -> None:
        if self.finished:
            return
        item = self.item
        elapsed = now - self.phase_started

        if self.phase == "ready":
            if self.countdown_s - elapsed <= 0:
                self.phase, self.phase_started = "record", now
                self.track = []
                self.toast = ""

        elif self.phase == "record":
            if item.dynamic:
                self.track.append(motion_features(observation))
                self.toast = f"PERFORM  ({len(self.track)} frames)"
                if len(self.track) >= self.settings.sequence_length:
                    self._store_dynamic(item.name)
                    self.collected += 1
                    self.track = []
                    self.phase, self.phase_started = "gap", now
            else:
                if observation.any or item.name == NOTHING:
                    self._store_static(item.name, observation)
                    self.collected += 1
                    self.toast = "HOLD"
                else:
                    self.toast = "show your hands"
                if self.collected >= self.target:
                    self.phase, self.phase_started = "done", now

        elif self.phase == "gap":
            self.toast = "reset your hands..."
            if self.collected >= self.target:
                self.phase, self.phase_started = "done", now
            elif elapsed > GAP_SECONDS:
                self.phase, self.phase_started = "record", now

        elif self.phase == "done":
            self.toast = f"{item.name} done"
            if elapsed > DONE_SECONDS:
                self.status[self.index] = "done"
                self._advance(now)

    # -- controls ---------------------------------------------------------

    def skip(self, now: float) -> None:
        if self.finished:
            return
        self.skipped.append(self.item.name)
        self.status[self.index] = "skipped"
        self._advance(now)

    def redo(self, now: float) -> int:
        """Throw away this attempt's samples and restart the countdown."""
        if self.finished:
            return 0
        item = self.item
        removed = self._store_for(item).remove_last(item.name, self.rows)
        left = max(0, self.recorded.get(item.name, 0) - removed)
        if left:
            self.recorded[item.name] = left
        else:
            self.recorded.pop(item.name, None)
        self.collected = 0
        self.rows = 0
        self.track = []
        self.phase, self.phase_started = "ready", now
        self.toast = ""
        return removed

    def stop(self) -> None:
        """End early. Everything recorded so far is kept."""
        if self.finished:
            return
        self.aborted = True
        self.finished = True
        if self.status[self.index] == "current":
            self.status[self.index] = "stopped"
        self.toast = "stopped - progress saved"
        self.persist()

    # -- view -------------------------------------------------------------

    def state(self, now: float) -> dict:
        item = self.item
        countdown = 0
        if self.phase == "ready" and not self.finished:
            remaining = self.countdown_s - (now - self.phase_started)
            countdown = int(math.ceil(remaining)) if remaining > 0 else 0
        return {
            "active": self.active,
            "finished": self.finished,
            "aborted": self.aborted,
            "index": self.index,
            "total": len(self.items),
            "name": item.name,
            "kind": item.kind,
            "hint": item.hint,
            "phase": "finished" if self.finished else self.phase,
            "collected": self.collected,
            "target": self.target,
            "countdown": countdown,
            "toast": self.toast,
            "recorded": dict(self.recorded),
            "skipped": list(self.skipped),
            "queue": [
                {"name": it.name, "kind": it.kind, "status": st}
                for it, st in zip(self.items, self.status)
            ],
        }

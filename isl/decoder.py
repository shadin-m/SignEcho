"""From a stream of per-frame guesses to text on screen.

A classifier that is right 95% of the time still produces garbage if you paste
every frame's guess into a sentence - at 30fps that is 30 characters a second.
Two mechanisms fix that:

:class:`StabilityGate`
    A sign is only committed once the same label has won several consecutive
    frames above a confidence floor. After a commit there is a cooldown, and
    (optionally) the sign must be released before it can fire again, so holding
    "B" gives you one B rather than forty.

:class:`SentenceBuilder`
    Turns committed labels into text, handling control gestures, word breaks
    when the hands leave frame, and undo.

Both take an explicit ``now`` timestamp so their behaviour is deterministic and
testable rather than depending on wall-clock timing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .labels import BY_NAME, Group, get

NOTHING = "__NOTHING__"
SPACE = "__SPACE__"
BACKSPACE = "__BACKSPACE__"
CLEAR = "__CLEAR__"

CONTROL_LABELS = {NOTHING, SPACE, BACKSPACE, CLEAR}


@dataclass
class Commit:
    """A sign that made it past the gate."""

    label: str
    confidence: float
    at: float
    source: str = "static"


class StabilityGate:
    """Debounces a noisy per-frame label stream into discrete commits."""

    def __init__(
        self,
        *,
        stable_frames: int = 8,
        min_confidence: float = 0.72,
        cooldown_s: float = 0.65,
        repeat_requires_break: bool = True,
    ) -> None:
        self.stable_frames = max(1, int(stable_frames))
        self.min_confidence = float(min_confidence)
        self.cooldown_s = float(cooldown_s)
        self.repeat_requires_break = bool(repeat_requires_break)

        self._window: deque[str] = deque(maxlen=self.stable_frames)
        self._confidences: deque[float] = deque(maxlen=self.stable_frames)
        self._last_commit: str | None = None
        self._last_commit_at: float = float("-inf")
        self._released = True

    # -- introspection (the live app draws these) -------------------------

    @property
    def progress(self) -> float:
        """0..1 - how close the current candidate is to committing."""
        if not self._window:
            return 0.0
        newest = self._window[-1]
        agreeing = sum(1 for lab in self._window if lab == newest)
        return min(1.0, agreeing / self.stable_frames)

    @property
    def candidate(self) -> str | None:
        return self._window[-1] if self._window else None

    @property
    def last_commit(self) -> str | None:
        return self._last_commit

    def reset(self) -> None:
        self._window.clear()
        self._confidences.clear()
        self._last_commit = None
        self._last_commit_at = float("-inf")
        self._released = True

    # -- the gate ---------------------------------------------------------

    def push(self, label: str | None, confidence: float, now: float) -> Commit | None:
        """Feed one frame's prediction. Returns a :class:`Commit` or ``None``."""
        if label is None or label == NOTHING or confidence < self.min_confidence:
            # A weak or empty frame counts as releasing the previous sign.
            self._window.clear()
            self._confidences.clear()
            self._released = True
            return None

        if self._window and label != self._window[-1]:
            self._window.clear()
            self._confidences.clear()
            self._released = True

        self._window.append(label)
        self._confidences.append(float(confidence))

        if len(self._window) < self.stable_frames:
            return None
        if any(lab != label for lab in self._window):
            return None
        if now - self._last_commit_at < self.cooldown_s:
            return None
        if self.repeat_requires_break and label == self._last_commit and not self._released:
            return None

        mean_conf = sum(self._confidences) / len(self._confidences)
        self._last_commit = label
        self._last_commit_at = now
        self._released = False
        self._window.clear()
        self._confidences.clear()
        return Commit(label=label, confidence=mean_conf, at=now)


@dataclass
class SentenceBuilder:
    """Accumulates committed signs into a line of text."""

    auto_space_after_s: float = 1.6
    max_history: int = 64

    text: str = ""
    _last_activity: float = field(default=0.0, repr=False)
    _pending_space: bool = field(default=False, repr=False)
    _history: list[str] = field(default_factory=list, repr=False)
    _committed: list[Commit] = field(default_factory=list, repr=False)

    # -- history ----------------------------------------------------------

    def _snapshot(self) -> None:
        self._history.append(self.text)
        if len(self._history) > self.max_history:
            self._history.pop(0)

    def undo(self) -> bool:
        if not self._history:
            return False
        self.text = self._history.pop()
        if self._committed:
            self._committed.pop()
        return True

    @property
    def commits(self) -> list[Commit]:
        return list(self._committed)

    # -- input ------------------------------------------------------------

    def observe_hands(self, present: bool, now: float) -> None:
        """Tell the builder whether hands are currently in frame.

        Hands leaving for a while is how a word boundary is signalled without
        needing a dedicated gesture.
        """
        if present:
            self._last_activity = now
            self._pending_space = False
        elif (
            self.text
            and not self.text.endswith(" ")
            and not self._pending_space
            and now - self._last_activity >= self.auto_space_after_s
        ):
            self._snapshot()
            self.text += " "
            self._pending_space = True

    def apply(self, commit: Commit) -> str | None:
        """Apply a commit. Returns a short description of what changed."""
        name = commit.label
        self._committed.append(commit)

        if name == NOTHING:
            self._committed.pop()
            return None

        if name == BACKSPACE:
            if not self.text:
                self._committed.pop()
                return None
            self._snapshot()
            self.text = self.text[:-1]
            return "backspace"

        if name == CLEAR:
            if not self.text:
                self._committed.pop()
                return None
            self._snapshot()
            self.text = ""
            return "clear"

        if name == SPACE:
            if not self.text or self.text.endswith(" "):
                self._committed.pop()
                return None
            self._snapshot()
            self.text += " "
            return "space"

        label = BY_NAME.get(name) or get(name)
        piece = label.output

        self._snapshot()
        if label.group is Group.WORD:
            if self.text and not self.text.endswith(" "):
                self.text += " "
            self.text += piece + " "
        else:
            self.text += piece
        return piece

    # -- editing ----------------------------------------------------------

    def backspace(self) -> None:
        if self.text:
            self._snapshot()
            self.text = self.text[:-1]

    def space(self) -> None:
        if self.text and not self.text.endswith(" "):
            self._snapshot()
            self.text += " "

    def clear(self) -> None:
        if self.text:
            self._snapshot()
        self.text = ""
        self._committed.clear()

    # -- output -----------------------------------------------------------

    @property
    def display(self) -> str:
        return self.text

    @property
    def words(self) -> list[str]:
        return [w for w in self.text.split(" ") if w]

    def wrapped(self, width: int) -> list[str]:
        """Word-wrap for the on-screen caption box."""
        if not self.text:
            return [""]
        lines: list[str] = []
        current = ""
        for word in self.text.split(" "):
            candidate = word if not current else f"{current} {word}"
            if len(candidate) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                while len(word) > width:
                    lines.append(word[:width])
                    word = word[width:]
                current = word
        lines.append(current)
        if self.text.endswith(" ") and lines and len(lines[-1]) < width:
            lines[-1] += " "
        return lines or [""]

"""The ISL label inventory.

Indian Sign Language uses a **two-handed** manual alphabet derived from the
British/Irish tradition, unlike the one-handed ASL alphabet. That drives two
design decisions in this project:

* the feature extractor always reserves slots for two hands, and
* signs are recorded and matched with the dominant/non-dominant roles kept
  distinct (with an optional mirrored copy so left-handed signers work too).

Known, well-documented properties of this alphabet that the enrollment wizard
surfaces as hints:

* the five vowels A, E, I, O, U are made by the dominant index finger touching
  the thumb, index, middle, ring and little finger of the passive hand in turn;
* C, D, J, K, P, Q, T, V, X and Y trace the shape of the letter itself;
* B, F, G, L, M, N, R, S and W suggest the letter's shape;
* H and Z bear no strong relation to the letter shape;
* J and Z involve movement, so they are registered as dynamic signs.

Everything else is deliberately left as a neutral prompt: the canonical
reference is an ISL fingerspelling chart (ISLRTC publishes one), not a
paraphrase invented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class Kind(str, Enum):
    """Whether a sign is a single pose or a movement."""

    STATIC = "static"
    DYNAMIC = "dynamic"


class Group(str, Enum):
    DIGIT = "digit"
    LETTER = "letter"
    WORD = "word"
    CONTROL = "control"


@dataclass(frozen=True)
class Label:
    name: str
    group: Group
    kind: Kind
    hands: int  # 1 or 2; a hint for the user, not a hard constraint
    hint: str = ""
    emits: str | None = None  # text produced; defaults to the label name

    @property
    def output(self) -> str:
        return self.name if self.emits is None else self.emits


# ---------------------------------------------------------------------------
# Digits
# ---------------------------------------------------------------------------

_DIGITS = [
    Label("0", Group.DIGIT, Kind.STATIC, 1, "Closed circle of thumb and fingers."),
    Label("1", Group.DIGIT, Kind.STATIC, 1, "Index finger extended."),
    Label("2", Group.DIGIT, Kind.STATIC, 1, "Index and middle extended."),
    Label("3", Group.DIGIT, Kind.STATIC, 1, "Index, middle and ring extended."),
    Label("4", Group.DIGIT, Kind.STATIC, 1, "Four fingers extended, thumb folded in."),
    Label("5", Group.DIGIT, Kind.STATIC, 1, "Open palm, all five digits extended."),
    Label("6", Group.DIGIT, Kind.STATIC, 1, "See your ISL number chart."),
    Label("7", Group.DIGIT, Kind.STATIC, 1, "See your ISL number chart."),
    Label("8", Group.DIGIT, Kind.STATIC, 1, "See your ISL number chart."),
    Label("9", Group.DIGIT, Kind.STATIC, 1, "See your ISL number chart."),
]

# ---------------------------------------------------------------------------
# Two-handed alphabet
# ---------------------------------------------------------------------------

_VOWEL_HINTS = {
    "A": "Dominant index touches the THUMB of the passive hand.",
    "E": "Dominant index touches the INDEX finger of the passive hand.",
    "I": "Dominant index touches the MIDDLE finger of the passive hand.",
    "O": "Dominant index touches the RING finger of the passive hand.",
    "U": "Dominant index touches the LITTLE finger of the passive hand.",
}

_TRACES_SHAPE = set("CDJKPQTVXY")
_SUGGESTS_SHAPE = set("BFGLMNRSW")
_ARBITRARY = set("HZ")
_MOVING_LETTERS = set("JZ")  # drawn in the air, so treated as dynamic


def _letter_hint(ch: str) -> str:
    if ch in _VOWEL_HINTS:
        return _VOWEL_HINTS[ch]
    if ch in _TRACES_SHAPE:
        base = f"Both hands trace the shape of the letter {ch}."
    elif ch in _SUGGESTS_SHAPE:
        base = f"Two-handed shape suggesting the letter {ch}."
    elif ch in _ARBITRARY:
        base = f"Two-handed letter {ch} (no shape relation - check your chart)."
    else:  # pragma: no cover - every A-Z letter is covered above
        base = f"Two-handed ISL letter {ch}."
    if ch in _MOVING_LETTERS:
        base += " Involves movement - hold the motion for the whole capture."
    return base


_LETTERS = [
    Label(
        ch,
        Group.LETTER,
        Kind.DYNAMIC if ch in _MOVING_LETTERS else Kind.STATIC,
        1 if ch in "CO" else 2,
        _letter_hint(ch),
    )
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
]

# ---------------------------------------------------------------------------
# Starter word lexicon
#
# These are label slots for common ISL vocabulary. Static entries are single
# held poses; dynamic entries need movement, so they train the sequence head.
# Add your own with `python -m isl labels --add`.
# ---------------------------------------------------------------------------

_STATIC_WORDS = [
    "YES", "NO", "STOP", "GOOD", "BAD", "OK", "ME", "YOU", "HE_SHE", "WE",
    "MORE", "ENOUGH", "SMALL", "BIG", "HOT", "COLD", "WATER", "FOOD", "HOUSE",
    "SCHOOL", "BOOK", "MONEY", "TIME", "TODAY", "MOTHER", "FATHER", "FRIEND",
    "DOCTOR", "TEACHER", "NAME",
]

_DYNAMIC_WORDS = [
    "HELLO", "GOODBYE", "THANK_YOU", "SORRY", "PLEASE", "WELCOME", "HELP",
    "PLEASE_WAIT", "HOW_ARE_YOU", "I_LOVE_YOU", "COME", "GO", "EAT", "DRINK",
    "SLEEP", "WORK", "STUDY", "UNDERSTAND", "NOT_UNDERSTAND", "REPEAT",
    "QUESTION", "WHERE", "WHAT", "WHEN", "WHO", "WHY", "HAPPY", "SAD",
    "FAMILY", "HOSPITAL",
]


def _word_label(name: str, kind: Kind) -> Label:
    return Label(
        name,
        Group.WORD,
        kind,
        2,
        f"ISL sign for '{name.replace('_', ' ').lower()}'.",
        emits=name.replace("_", " ").lower(),
    )


_WORDS = [_word_label(w, Kind.STATIC) for w in _STATIC_WORDS]
_WORDS += [_word_label(w, Kind.DYNAMIC) for w in _DYNAMIC_WORDS]

# ---------------------------------------------------------------------------
# Control gestures (drive the text buffer rather than adding characters)
# ---------------------------------------------------------------------------

_CONTROLS = [
    Label("__SPACE__", Group.CONTROL, Kind.STATIC, 1,
          "Pick any pose you do not use elsewhere - e.g. flat open palm held still.",
          emits=" "),
    Label("__BACKSPACE__", Group.CONTROL, Kind.STATIC, 1,
          "Pick a distinct pose - e.g. closed fist, thumb pointing left.",
          emits="\b"),
    Label("__CLEAR__", Group.CONTROL, Kind.DYNAMIC, 2,
          "A clear sweeping motion with both open hands.",
          emits="\x18"),
    Label("__NOTHING__", Group.CONTROL, Kind.STATIC, 0,
          "Rest pose / hands doing nothing. Record this - it stops false fires.",
          emits=""),
]


ALL_LABELS: list[Label] = _DIGITS + _LETTERS + _WORDS + _CONTROLS
BY_NAME: dict[str, Label] = {lab.name: lab for lab in ALL_LABELS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get(name: str) -> Label:
    """Look up a label, falling back to a sensible custom static label."""
    if name in BY_NAME:
        return BY_NAME[name]
    return Label(name, Group.WORD, Kind.STATIC, 2, "Custom label.")


def of_kind(kind: Kind) -> list[Label]:
    return [lab for lab in ALL_LABELS if lab.kind is kind]


def of_group(group: Group) -> list[Label]:
    return [lab for lab in ALL_LABELS if lab.group is group]


def expand(spec: str) -> list[str]:
    """Turn a CLI label spec into concrete label names.

    Accepts comma separated items, each of which may be:
      * a group name: ``letters``, ``digits``, ``words``, ``controls``, ``all``
      * a range: ``A-Z``, ``0-9``
      * a single label: ``HELLO``

    >>> expand("A-C,digits")[:5]
    ['A', 'B', 'C', '0', '1']
    """
    out: list[str] = []
    seen: set[str] = set()

    def push(name: str) -> None:
        if name not in seen:
            seen.add(name)
            out.append(name)

    for chunk in (c.strip() for c in spec.split(",")):
        if not chunk:
            continue
        low = chunk.lower()
        if low in ("all", "*"):
            for lab in ALL_LABELS:
                push(lab.name)
        elif low in ("letter", "letters", "alphabet"):
            for lab in of_group(Group.LETTER):
                push(lab.name)
        elif low in ("digit", "digits", "numbers"):
            for lab in of_group(Group.DIGIT):
                push(lab.name)
        elif low in ("word", "words", "lexicon"):
            for lab in of_group(Group.WORD):
                push(lab.name)
        elif low in ("control", "controls"):
            for lab in of_group(Group.CONTROL):
                push(lab.name)
        elif low in ("static",):
            for lab in of_kind(Kind.STATIC):
                push(lab.name)
        elif low in ("dynamic",):
            for lab in of_kind(Kind.DYNAMIC):
                push(lab.name)
        elif "-" in chunk and len(chunk) == 3 and chunk[1] == "-":
            lo, hi = chunk[0].upper(), chunk[2].upper()
            if ord(lo) <= ord(hi):
                for code in range(ord(lo), ord(hi) + 1):
                    push(chr(code))
        else:
            push(chunk.upper() if len(chunk) == 1 else chunk)
    return out


def summary() -> str:
    lines = [
        f"{'GROUP':<10}{'STATIC':>8}{'DYNAMIC':>9}{'TOTAL':>7}",
        "-" * 34,
    ]
    for group in Group:
        labs = of_group(group)
        s = sum(1 for lab in labs if lab.kind is Kind.STATIC)
        d = len(labs) - s
        lines.append(f"{group.value:<10}{s:>8}{d:>9}{len(labs):>7}")
    lines.append("-" * 34)
    total_static = len(of_kind(Kind.STATIC))
    lines.append(
        f"{'ALL':<10}{total_static:>8}{len(ALL_LABELS) - total_static:>9}{len(ALL_LABELS):>7}"
    )
    return "\n".join(lines)


def names(labels: Iterable[Label] | None = None) -> list[str]:
    return [lab.name for lab in (labels if labels is not None else ALL_LABELS)]

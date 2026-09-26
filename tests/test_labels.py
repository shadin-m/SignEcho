"""The ISL label inventory."""

from __future__ import annotations

from isl.labels import (
    ALL_LABELS,
    BY_NAME,
    Group,
    Kind,
    expand,
    get,
    of_group,
    of_kind,
    summary,
)


def test_alphabet_is_complete():
    letters = {lab.name for lab in of_group(Group.LETTER)}
    assert letters == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_digits_are_complete():
    digits = {lab.name for lab in of_group(Group.DIGIT)}
    assert digits == {str(d) for d in range(10)}


def test_every_label_name_is_unique():
    names = [lab.name for lab in ALL_LABELS]
    assert len(names) == len(set(names))


def test_every_label_has_a_hint():
    missing = [lab.name for lab in ALL_LABELS if not lab.hint]
    assert missing == [], f"labels without a hint: {missing}"


def test_vowels_carry_the_documented_two_handed_hint():
    """ISL vowels are made by touching the passive hand's digits in order."""
    expected = ["THUMB", "INDEX", "MIDDLE", "RING", "LITTLE"]
    for letter, digit in zip("AEIOU", expected):
        assert digit in BY_NAME[letter].hint.upper(), f"{letter} hint is wrong"


def test_moving_letters_are_registered_as_dynamic():
    assert BY_NAME["J"].kind is Kind.DYNAMIC
    assert BY_NAME["Z"].kind is Kind.DYNAMIC
    assert BY_NAME["A"].kind is Kind.STATIC


def test_control_labels_emit_the_right_text():
    assert BY_NAME["__SPACE__"].output == " "
    assert BY_NAME["__NOTHING__"].output == ""
    assert BY_NAME["__BACKSPACE__"].output == "\b"


def test_word_labels_emit_readable_text():
    assert BY_NAME["THANK_YOU"].output == "thank you"
    assert BY_NAME["HELLO"].output == "hello"


def test_letters_emit_themselves():
    assert BY_NAME["Q"].output == "Q"
    assert BY_NAME["7"].output == "7"


def test_unknown_labels_fall_back_gracefully():
    label = get("MY_CUSTOM_SIGN")
    assert label.name == "MY_CUSTOM_SIGN"
    assert label.kind is Kind.STATIC
    assert label.output == "MY_CUSTOM_SIGN"


class TestExpand:
    def test_ranges(self):
        assert expand("A-E") == ["A", "B", "C", "D", "E"]
        assert expand("0-3") == ["0", "1", "2", "3"]

    def test_group_names(self):
        assert len(expand("letters")) == 26
        assert len(expand("digits")) == 10
        assert len(expand("all")) == len(ALL_LABELS)

    def test_combining_specs_deduplicates(self):
        names = expand("A-C,letters")
        assert names[:3] == ["A", "B", "C"]
        assert len(names) == 26

    def test_explicit_names_pass_through(self):
        assert expand("HELLO,THANK_YOU") == ["HELLO", "THANK_YOU"]

    def test_single_characters_are_upper_cased(self):
        assert expand("a,b") == ["A", "B"]

    def test_kind_filters(self):
        assert set(expand("dynamic")) == {lab.name for lab in of_kind(Kind.DYNAMIC)}

    def test_empty_and_whitespace_are_ignored(self):
        assert expand(" , ,A, ") == ["A"]

    def test_backwards_range_yields_nothing(self):
        assert expand("Z-A") == []


def test_summary_renders():
    text = summary()
    assert "letter" in text
    assert "ALL" in text

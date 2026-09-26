"""The decoder - the part that stops 30fps of guesses becoming 30 letters."""

from __future__ import annotations

from isl.decoder import (
    BACKSPACE,
    CLEAR,
    NOTHING,
    SPACE,
    Commit,
    SentenceBuilder,
    StabilityGate,
)


def _gate(**kwargs) -> StabilityGate:
    options = dict(
        stable_frames=4, min_confidence=0.7, cooldown_s=0.5, repeat_requires_break=True
    )
    options.update(kwargs)
    return StabilityGate(**options)


def _feed(gate: StabilityGate, label, n: int, confidence=0.9, start=0.0, step=0.033):
    commits = []
    for i in range(n):
        commit = gate.push(label, confidence, start + i * step)
        if commit is not None:
            commits.append(commit)
    return commits


class TestStabilityGate:
    def test_a_single_frame_does_not_commit(self):
        gate = _gate()
        assert gate.push("A", 0.99, 0.0) is None

    def test_commits_after_enough_agreeing_frames(self):
        gate = _gate()
        commits = _feed(gate, "A", 4)
        assert len(commits) == 1
        assert commits[0].label == "A"
        assert commits[0].confidence > 0.8

    def test_low_confidence_never_commits(self):
        gate = _gate()
        assert _feed(gate, "A", 20, confidence=0.5) == []

    def test_flickering_labels_never_commit(self):
        gate = _gate()
        commits = []
        for i in range(24):
            commit = gate.push("A" if i % 2 else "B", 0.95, i * 0.033)
            if commit:
                commits.append(commit)
        assert commits == []

    def test_holding_a_sign_emits_it_once(self):
        """The core requirement: hold B for a second, get one B."""
        gate = _gate()
        commits = _feed(gate, "B", 40)
        assert len(commits) == 1

    def test_a_sign_can_repeat_after_a_break(self):
        gate = _gate()
        assert len(_feed(gate, "L", 4, start=0.0)) == 1
        gate.push(None, 0.0, 0.3)  # hands drop: the sign is released
        assert len(_feed(gate, "L", 4, start=1.0)) == 1

    def test_cooldown_blocks_an_immediate_second_commit(self):
        gate = _gate(cooldown_s=5.0, repeat_requires_break=False)
        assert len(_feed(gate, "A", 4, start=0.0)) == 1
        gate.push(None, 0.0, 0.2)
        assert _feed(gate, "A", 8, start=0.3) == []

    def test_different_signs_commit_in_order(self):
        gate = _gate(cooldown_s=0.0)
        got = []
        for label in ("H", "E", "L", "O"):
            got += [c.label for c in _feed(gate, label, 4, start=len(got) * 2.0)]
        assert got == ["H", "E", "L", "O"]

    def test_nothing_label_is_treated_as_no_sign(self):
        gate = _gate()
        assert _feed(gate, NOTHING, 20) == []

    def test_progress_reports_how_close_a_commit_is(self):
        gate = _gate(stable_frames=4)
        assert gate.progress == 0.0
        gate.push("A", 0.9, 0.0)
        assert 0.0 < gate.progress < 1.0
        gate.push("A", 0.9, 0.01)
        assert gate.progress == 0.5

    def test_reset_clears_state(self):
        gate = _gate()
        _feed(gate, "A", 4)
        gate.reset()
        assert gate.last_commit is None
        assert gate.progress == 0.0


class TestSentenceBuilder:
    def test_letters_accumulate(self):
        builder = SentenceBuilder()
        for i, letter in enumerate("HELLO"):
            builder.apply(Commit(letter, 0.9, float(i)))
        assert builder.text == "HELLO"

    def test_word_labels_are_spaced_and_lowercased(self):
        builder = SentenceBuilder()
        builder.apply(Commit("THANK_YOU", 0.9, 0.0))
        builder.apply(Commit("HELLO", 0.9, 1.0))
        assert builder.text == "thank you hello "
        assert builder.words == ["thank", "you", "hello"]

    def test_space_control_inserts_one_space(self):
        builder = SentenceBuilder()
        builder.apply(Commit("A", 0.9, 0.0))
        builder.apply(Commit(SPACE, 0.9, 1.0))
        builder.apply(Commit(SPACE, 0.9, 2.0))  # no double spaces
        builder.apply(Commit("B", 0.9, 3.0))
        assert builder.text == "A B"

    def test_leading_space_is_ignored(self):
        builder = SentenceBuilder()
        builder.apply(Commit(SPACE, 0.9, 0.0))
        assert builder.text == ""

    def test_backspace_removes_one_character(self):
        builder = SentenceBuilder()
        for letter in "CAT":
            builder.apply(Commit(letter, 0.9, 0.0))
        builder.apply(Commit(BACKSPACE, 0.9, 1.0))
        assert builder.text == "CA"

    def test_backspace_on_empty_text_is_a_no_op(self):
        builder = SentenceBuilder()
        builder.apply(Commit(BACKSPACE, 0.9, 0.0))
        assert builder.text == ""

    def test_clear_empties_the_line(self):
        builder = SentenceBuilder()
        for letter in "ABC":
            builder.apply(Commit(letter, 0.9, 0.0))
        builder.apply(Commit(CLEAR, 0.9, 1.0))
        assert builder.text == ""

    def test_nothing_label_changes_nothing(self):
        builder = SentenceBuilder()
        builder.apply(Commit("A", 0.9, 0.0))
        builder.apply(Commit(NOTHING, 0.9, 1.0))
        assert builder.text == "A"
        assert len(builder.commits) == 1

    def test_undo_steps_back(self):
        builder = SentenceBuilder()
        for letter in "ABC":
            builder.apply(Commit(letter, 0.9, 0.0))
        assert builder.undo() is True
        assert builder.text == "AB"
        assert builder.undo() is True
        assert builder.text == "A"

    def test_undo_on_fresh_builder_returns_false(self):
        assert SentenceBuilder().undo() is False

    def test_hands_leaving_frame_inserts_a_word_break(self):
        builder = SentenceBuilder(auto_space_after_s=1.0)
        builder.apply(Commit("H", 0.9, 0.0))
        builder.apply(Commit("I", 0.9, 0.1))
        builder.observe_hands(True, 0.2)
        builder.observe_hands(False, 0.5)
        assert builder.text == "HI"
        builder.observe_hands(False, 1.5)
        assert builder.text == "HI "
        builder.observe_hands(False, 3.0)
        assert builder.text == "HI"  + " "  # only one space is ever added

    def test_no_auto_space_on_an_empty_line(self):
        builder = SentenceBuilder(auto_space_after_s=0.5)
        builder.observe_hands(False, 10.0)
        assert builder.text == ""

    def test_wrapping_respects_the_width(self):
        builder = SentenceBuilder()
        builder.text = "the quick brown fox jumps over the lazy dog"
        lines = builder.wrapped(12)
        assert all(len(line) <= 12 for line in lines)
        assert " ".join(lines).split() == builder.text.split()

    def test_wrapping_breaks_an_over_long_word(self):
        builder = SentenceBuilder()
        builder.text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lines = builder.wrapped(10)
        assert all(len(line) <= 10 for line in lines)
        assert "".join(lines) == builder.text

    def test_wrapping_empty_text(self):
        assert SentenceBuilder().wrapped(20) == [""]


def test_end_to_end_gate_into_sentence():
    """Simulate a noisy stream and check the text that comes out."""
    gate = _gate(stable_frames=3, cooldown_s=0.0)
    builder = SentenceBuilder(auto_space_after_s=0.5)

    script = [
        ("H", 0.95, 6),   # held, should commit once
        (None, 0.0, 3),   # released
        ("I", 0.92, 5),
        (None, 0.0, 3),
        ("B", 0.40, 8),   # too uncertain, must be dropped
        (None, 0.0, 3),
        ("!", 0.95, 1),   # too brief
    ]

    now = 0.0
    for label, confidence, frames in script:
        for _ in range(frames):
            commit = gate.push(label, confidence, now)
            builder.observe_hands(label is not None, now)
            if commit:
                builder.apply(commit)
            now += 0.05

    assert builder.text == "HI"

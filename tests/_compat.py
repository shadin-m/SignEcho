"""``raises`` / ``approx`` that work with or without pytest.

The suite is written in pytest style because that is what most people have,
but it must also run on a bare interpreter (``python tests/run_tests.py``) so
nobody is blocked from verifying the build.
"""

from __future__ import annotations

from contextlib import contextmanager

try:  # pragma: no cover - depends on the environment
    import pytest

    raises = pytest.raises
    approx = pytest.approx
    HAVE_PYTEST = True

except ImportError:  # pragma: no cover
    HAVE_PYTEST = False

    class _Approx:
        def __init__(self, expected, rel=1e-6, abs=1e-9):
            self.expected = expected
            self.rel = rel
            self.abs = abs

        def __eq__(self, other) -> bool:
            try:
                import numpy as np

                return bool(
                    np.allclose(np.asarray(other, dtype=float),
                                np.asarray(self.expected, dtype=float),
                                rtol=self.rel, atol=self.abs)
                )
            except Exception:  # noqa: BLE001
                return abs(float(other) - float(self.expected)) <= self.abs

        def __repr__(self) -> str:
            return f"approx({self.expected!r})"

    def approx(expected, rel=1e-6, abs=1e-9):  # type: ignore[misc]
        return _Approx(expected, rel, abs)

    class _RaisesContext:
        def __init__(self, expected):
            self.expected = expected
            self.value: BaseException | None = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            if exc_type is None:
                name = getattr(self.expected, "__name__", str(self.expected))
                raise AssertionError(f"expected {name} to be raised, nothing was")
            if not issubclass(exc_type, self.expected):
                return False
            self.value = exc
            return True

    @contextmanager
    def _raises_cm(expected):
        ctx = _RaisesContext(expected)
        with ctx:
            yield ctx

    def raises(expected):  # type: ignore[misc]
        return _RaisesContext(expected)

#!/usr/bin/env python3
"""Run the test suite without pytest.

    python tests/run_tests.py          # everything
    python tests/run_tests.py features # only test_features.py

If you have pytest, ``pytest -q`` works too and gives nicer output.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def collect(module) -> list[tuple[str, callable]]:
    cases: list[tuple[str, callable]] = []
    for name, obj in sorted(vars(module).items()):
        if name.startswith("test_") and inspect.isfunction(obj):
            cases.append((f"{module.__name__}.{name}", obj))
        elif name.startswith("Test") and inspect.isclass(obj):
            instance = obj()
            for method_name, method in sorted(vars(obj).items()):
                if method_name.startswith("test_") and inspect.isfunction(method):
                    cases.append(
                        (f"{module.__name__}.{name}.{method_name}",
                         getattr(instance, method_name))
                    )
    return cases


def main(argv: list[str]) -> int:
    patterns = argv[1:]
    modules = sorted(p.stem for p in HERE.glob("test_*.py"))
    if patterns:
        modules = [m for m in modules if any(p in m for p in patterns)]

    passed: list[str] = []
    failed: list[tuple[str, str]] = []
    started = time.perf_counter()

    for module_name in modules:
        module = importlib.import_module(module_name)
        for case_name, case in collect(module):
            try:
                case()
            except Exception:  # noqa: BLE001
                failed.append((case_name, traceback.format_exc()))
                sys.stdout.write("F")
            else:
                passed.append(case_name)
                sys.stdout.write(".")
            sys.stdout.flush()

    elapsed = time.perf_counter() - started
    print("\n")
    for name, tb in failed:
        print(f"FAILED {name}\n{tb}")
    print(f"{len(passed)} passed, {len(failed)} failed in {elapsed:.2f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

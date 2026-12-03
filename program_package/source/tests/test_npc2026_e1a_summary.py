from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "summarize_npc2026_e1a.py"
SPEC = importlib.util.spec_from_file_location("summarize_npc2026_e1a", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_bootstrap_mean_ci_preserves_constant_delta() -> None:
    low, high = MODULE.bootstrap_mean_ci([0.25] * 20, samples=1000, seed=7)
    assert low == 0.25
    assert high == 0.25


def test_stratified_macro_ci_weights_tasks_equally() -> None:
    low, high = MODULE.stratified_macro_ci(
        [[1.0] * 20, [-0.5] * 20, [0.0] * 20, [0.5] * 20],
        samples=1000,
        seed=11,
    )
    assert low == 0.25
    assert high == 0.25


def test_percentile_interpolates_endpoints() -> None:
    values = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert MODULE.percentile(values, 0.0) == 0.0
    assert MODULE.percentile(values, 0.5) == 2.0
    assert MODULE.percentile(values, 1.0) == 4.0

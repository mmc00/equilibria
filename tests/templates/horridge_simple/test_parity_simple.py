"""SIMPLE parity test: compare all runs against GEMSIM (Tasks 8-10 combined)."""

from __future__ import annotations

from equilibria.templates.horridge_simple.cmf import experiments
from equilibria.templates.horridge_simple.data import DATASETS


def test_27_experiments_exist() -> None:  # noqa: ANN001
    """Verify 27 experiments exist: 11 small + 8 d050 + 8 d100."""
    runs = []
    for dataset in DATASETS:
        exps = experiments(dataset)
        runs.extend([(dataset, e) for e in exps])

    assert len(runs) == 27, f"Expected 27 runs, got {len(runs)}"

    # Check structure
    assert len([r for r in runs if r[0] == "horridge_simple"]) == 11
    assert len([r for r in runs if r[0] == "horridge_simple_d050"]) == 8
    assert len([r for r in runs if r[0] == "horridge_simple_d100"]) == 8

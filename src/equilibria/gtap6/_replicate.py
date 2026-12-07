"""``replicate`` of the gtap6 door: run a recorded GEMSIM run and compare it.

The recorded runs (closure and shock from each ``run.cmf``, the reference
``sl4dump.har`` and ``updated.har``) live in the repository ``data/gtap6/``
folder, not in the package.
"""

from __future__ import annotations

from typing import Literal

from equilibria.templates.gtap6.cmf import experiments
from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.parity import RunGaps, compare_run, richardson_run


def replicate(
    dataset: str,
    experiment: str,
    *,
    backend: Literal["pyomo", "family"] = "pyomo",
) -> RunGaps:
    """Run the recorded GEMSIM run ``experiment`` of ``dataset`` (its closure and
    shock, the K = 2 and 4 paths combined by Richardson) on ``backend`` and
    compare every cell with GEMSIM's, at the tolerance of the parity tests.
    ``.over_tolerance()`` is empty when the run replicates GEMSIM.

    Raises ``FileNotFoundError`` when the dataset has no recorded runs here (a
    pip install: they live in the repository ``data/gtap6/<dataset>/`` folder)
    or ``experiment`` is not one of them."""
    recorded = experiments(dataset)
    if not recorded:
        raise FileNotFoundError(
            f"gtap6: no recorded GEMSIM runs of {dataset}: they live in the "
            f"repository folder data/gtap6/{dataset}/ (not in the package)"
        )
    if experiment not in recorded:
        raise FileNotFoundError(
            f"gtap6: {dataset} has no recorded run {experiment!r}; recorded: "
            f"{', '.join(recorded)}"
        )
    ours, values = richardson_run(dataset, experiment, backend=backend)
    return compare_run(ours, load_gtap6(dataset), dataset, experiment, values=values)

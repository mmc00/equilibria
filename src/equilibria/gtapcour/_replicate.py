"""``replicate`` of the gtapcour door: run a recorded GEMPACK run and compare it.

The recorded runs (closure and shock from each Command file, the reference
``sl4dump.har`` and ``updated.har``) live in the repository
``data/gtapcour/`` folder, not in the package.
"""

from __future__ import annotations

from typing import Literal

from equilibria.templates.gtapcour.cmf import experiments
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.parity import (
    RunGaps,
    compare_run,
    hermite_run,
    richardson_run,
)


def replicate(
    dataset: str,
    experiment: str,
    *,
    backend: Literal["pyomo", "family"] = "pyomo",
) -> RunGaps:
    """Run the recorded run ``experiment`` of ``dataset`` (its closure and shock,
    walked as the parity tests walk it: on Pyomo the K and 2K paths combined by
    Richardson, 4/8 or 8/16 for the FTA runs; on JAX one Hermite path of 8
    nodes, ``hermite_run``) on ``backend`` and compare
    every cell with GEMPACK's, at the tolerance of the parity tests.
    ``.over_tolerance()`` is empty when the run replicates GEMPACK.

    Raises ``FileNotFoundError`` when the dataset has no recorded runs here (a
    pip install: they live in the repository ``data/gtapcour/<dataset>/``
    folder) or ``experiment`` is not one of them."""
    recorded = experiments(dataset)
    if not recorded:
        raise FileNotFoundError(
            f"gtapcour: no recorded GEMPACK runs of {dataset}: they live in the "
            f"repository folder data/gtapcour/{dataset}/ (not in the package)"
        )
    if experiment not in recorded:
        raise FileNotFoundError(
            f"gtapcour: {dataset} has no recorded run {experiment!r}; recorded: "
            f"{', '.join(recorded)}"
        )
    if backend == "family":
        ours, values, ends = hermite_run(dataset, experiment)
    else:
        ours, values, ends = richardson_run(dataset, experiment, backend=backend)
    return compare_run(
        ours, load_gtapcour(dataset), dataset, experiment, values=values, ends=ends
    )

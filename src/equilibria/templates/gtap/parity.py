"""GTAP v7 against a recorded GEMPACK run, in levels, cell by cell (map ``gtap7.yaml``).

``gempack_side`` reads the GEMPACK side (a levels ``.har`` plus ``VDFB`` from the base
and updated data); ``compare_run`` puts a solved exercise against a recorded GEMSIM
Gragg run of ``equilibria.templates.gtap.cmf`` (``scripts/gtap/compare_gempack_levels.py``
and ``compare_burfisher_gempack.py`` use the same pieces).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.compare import Mapping, Report, Solution, compare, from_har
from equilibria.compare.gtap7_side import equilibria_side, period_model_levels
from equilibria.sources import dataset_dir, reference
from equilibria.templates.gtap.cmf import run_dir


def gempack_side(har: Path, basedata: Path, updated: Path) -> Solution:
    """The levels ``.har`` of GEMPACK plus ``VDFB`` (pre: basedata; post: updated)."""
    sol = from_har(har)
    vdfb: dict[tuple[str, tuple[str, ...]], float] = {}
    for period, path in (("pre", basedata), ("post", updated)):
        ha = read_har(str(path))["VDFB"]
        arr = np.asarray(ha.array, dtype=float)
        for idx in np.ndindex(arr.shape):
            key = tuple(ha.set_elements[d][i] for d, i in enumerate(idx))
            vdfb[(period, key)] = float(arr[idx])
    return dataclasses.replace(
        sol,
        levels={**sol.levels, "VDFB": vdfb},
        ndim={**sol.ndim, "VDFB": 3},
    )


def compare_run(ex: Any, dataset: str, experiment: str) -> Report:
    """The solved exercise ``ex`` against the recorded Gragg run ``experiment`` of
    ``dataset``: its sltoht levels, ``basedata.har`` and the run's ``updated.har``."""
    from equilibria.blocks.gtap._derived_params import xscale_data

    p = ex.template.params
    ours = equilibria_side(period_model_levels(ex.model), dict(xscale_data(p, p.sets)))
    levels = reference(dataset, "sltoht", experiment=experiment, method="gragg")
    theirs = gempack_side(
        levels / "sl4levels.har",
        dataset_dir(dataset) / "basedata.har",
        run_dir(dataset, experiment) / "updated.har",
    )
    return compare(ours, theirs, Mapping.builtin("gtap7"))

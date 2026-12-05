"""GTAPCOUR against GEMSIM, cell by cell: gtap6's comparison
(``gtap6.parity.compare_run``) over GTAPCOUR's reports.

The reference of a run is its ``sl4dump.har`` (252 variables, named by their
long name: the order of the headers is not gtap6's) and its ``updated.har``
(gtap6's 24 value headers, plus ``CVR`` and ``SCAL``). Ours is two paths (K
and 2K steps, the shock in equal amounts of its level per step, as GEMSIM)
combined by Richardson. K is 4 (Richardson 4/8, about 0.85 min a run on
Pyomo), and 8 for the five FTA runs (``STEPS``), whose shock moves
``tms`` by up to -57 %: at 4/8 their EV_ALT(MOR) is 0.027 off GEMSIM and
WEV_ALT 0.040, at 8/16 0.0035 and 0.0057 (maintainer, 2026-12-05). The model
variables do not move with K. The tolerance is the maintainer's, set after
the measurement.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6 import parity as p6
from equilibria.templates.gtap6.reports import Result, richardson
from equilibria.templates.gtapcour.cmf import gemsim_run

# runs walked in more steps (K, 2K); every other run is (4, 8)
STEPS: dict[tuple[str, str], tuple[int, int]] = {
    ("gtapcour_28x3", e): (8, 16)
    for e in ("ftenfenr", "ftenfetr", "ftnefenr", "ftnefetr", "ftneuntr")
}
DEFAULT_STEPS: tuple[int, int] = (4, 8)
COURNOT_VALUES: tuple[str, ...] = ("CVR", "SCAL")


def steps_for(dataset: str, experiment: str) -> tuple[int, int]:
    return STEPS.get((dataset, experiment), DEFAULT_STEPS)


def richardson_run(
    dataset: str,
    experiment: str,
    steps: tuple[int, int] | None = None,
    solver: Callable[[], Any] | None = None,
) -> tuple[Result, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """Ours for one recorded run: the K and 2K paths combined by Richardson,
    gtap6's ``values`` (check-period values and their Richardson growth), and
    the updated ``CVR`` and ``SCAL`` (end-point levels of CV and SCALE)."""
    from equilibria.templates.gtap6.recipe import newton_relative
    from equilibria.templates.gtapcour.reports import path_states, results
    from equilibria.templates.gtapcour.template import run_exercise

    k, k2 = steps or steps_for(dataset, experiment)
    if k2 != 2 * k:
        raise ValueError(f"Richardson needs (K, 2K) steps, got {(k, k2)}")
    make = solver or newton_relative
    rs: list[Result] = []
    growth: list[dict[str, np.ndarray]] = []
    base: dict[str, np.ndarray] = {}
    cour: list[dict[str, np.ndarray]] = []
    for n in (k, k2):
        ex = run_exercise(dataset, experiment, steps=n, solver=make())
        cal = ex.template.calibration()
        states = path_states(ex.model, cal)
        rs.append(results(states, cal))
        growth.append(p6.value_growth(states[0], states[-1]))
        base = {h: np.array(p6._STATE_OF[h](states[0])) for h in p6.VALUE_HEADERS}
        cour.append({"CVR": states[-1].CV, "SCAL": states[-1].SCALE})
        del ex, states
        gc.collect()
    values = {h: (base[h], (4.0 * growth[1][h] - growth[0][h]) / 3.0)
              for h in p6.VALUE_HEADERS}  # fmt: skip
    ends = {h: (4.0 * cour[1][h] - cour[0][h]) / 3.0 for h in COURNOT_VALUES}
    return richardson(rs[0], rs[1]), values, ends


def compare_run(ours: Result, data: Any, dataset: str, experiment: str,
                values: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                ends: dict[str, np.ndarray] | None = None) -> p6.RunGaps:  # fmt: skip
    """gtap6's ``compare_run`` on GTAPCOUR's data (``GtapcourData``: its sets
    include OLIG_COMM), plus ``CVR`` and ``SCAL`` against ``updated.har``
    (relative gaps, in ``RunGaps.values``)."""
    gaps = p6.compare_run(ours, data, dataset, experiment, values)
    if ends is not None:
        upd = read_har(gemsim_run(dataset, experiment) / "updated.har",
                       select_headers=list(COURNOT_VALUES))  # fmt: skip
        for h in COURNOT_VALUES:
            new = np.asarray(upd[h].array, dtype=np.float64)
            g = p6.Gap()
            for idx in np.ndindex(new.shape):
                o, r = float(ends[h][idx]), float(new[idx])
                g.offer((o - r) / r if r else o - r, str(idx), o, r)
            gaps.values[h] = g
    return gaps

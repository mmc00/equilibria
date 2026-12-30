"""GTAPCOUR against GEMPACK, cell by cell: gtap6's comparison
(``gtap6.parity.compare_run``) over GTAPCOUR's reports.

The reference of a run (``cmf.reference_run``: gtapcour.exe at 20-40-60, or RunGTAP's
gtapcour.exe at 40-80-120 for the five FTA runs) is its ``sl4dump.har`` (252
variables, named by their long name: the order of the headers is not gtap6's)
and its ``updated.har``
(gtap6's 24 value headers, plus ``CVR`` and ``SCAL``). Ours is two paths (K
and 2K steps, the shock in equal amounts of its level per step, as GEMSIM)
combined by Richardson. K is 4 (Richardson 4/8, about 0.85 min a run on
Pyomo), and 8 for the five FTA runs (``STEPS``), whose shock moves
``tms`` by up to -57 %: at 4/8 their EV_ALT(MOR) is 0.027 off GEMSIM and
WEV_ALT 0.040, at 8/16 0.0035 and 0.0057 (maintainer, 2026-12-05). The model
variables do not move with K. The tolerance is the maintainer's, set after
the measurement. On the family backend ours is one path of ``NODES`` steps
and the reports on the Hermite path through them (``hermite_run``, change
gtapcour-hermite-path); ``richardson_run`` still runs there.

The tolerance (``TOL_POINTS``, ``TOL_REL``, ``TOL_VALUES``) is the
maintainer's (2026-12-05), with its evidence below and in the change's
measurement.md; its one exception is ``CELL_EXCEPTIONS``.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6 import parity as p6
from equilibria.templates.gtap6.reports import Result, percent, richardson
from equilibria.templates.gtapcour.cmf import GTAPCOURRun, reference_run

# runs walked in more steps (K, 2K); every other run is (4, 8)
STEPS_FTA: tuple[str, ...] = ("ftenfenr", "ftenfetr", "ftnefenr", "ftnefetr",
                              "ftneuntr")  # fmt: skip
STEPS: dict[tuple[str, str], tuple[int, int]] = {
    ("gtapcour_28x3", e): (8, 16) for e in STEPS_FTA
}
# on the family backend (JAX) the FTA runs walk 16/32 steps, where
# qiw(sgp,MOR) is inside the tolerance with no exception (0.78 minutes a run;
# maintainer, 2026-12-06, change gtapcour-jax)
STEPS_FAMILY: dict[tuple[str, str], tuple[int, int]] = {
    ("gtapcour_28x3", e): (16, 32) for e in STEPS_FTA
}
DEFAULT_STEPS: tuple[int, int] = (4, 8)
COURNOT_VALUES: tuple[str, ...] = ("CVR", "SCAL")

# The maintainer's tolerance (2026-12-05; measurement.md of specs/templates/
# gtapcour/changes/archive/2026-12-05-gtapcour-levels-template). A percent or
# Divisia cell is judged as a level, by the rule of the values: within
# TOL_REL of its level (1 + x/100), or within TOL_POINTS points where the
# level falls near zero (below -90 %, where TOL_REL is under the float32
# figures). gtap6 judges points only; GTAPCOUR moves cells by up to +3714 %,
# where 1e-4 points is below the float32 figures of sl4dump.har. Near 0 % the
# level rule allows 1e-3 points, 10x gtap6's (maintainer, 2026-12-05). GEMPACK
# against itself, on the six ml runs: GEMSIM 20-40-60 and RunGTAP's
# gtapcour.exe 20-40-60 differ by up to 1.7e-4 points, the exe at 40-80-120 by
# up to 2.3e-4, both signs, about 1e-6 relative (scratch VM run, not
# recorded). Measured worst, all 17 runs at a85635aa: 3e-6 relative for
# percent cells, 2e-6 for Divisia ones, outside the exception. Every
# updated.har value (and CVR, SCAL) within TOL_VALUES relative, as gtap6:
# measured worst 4.4e-6. A welfare cell (gtap6's
# ``is_welfare``) within TOL_WELFARE of its region's base income (maintainer,
# 2026-12-30): these are sums along the shock path, so the FTA runs keep more step
# error than gtap6's; measured worst 4.6e-7 (EV(MOR), ftneuntr) on the 29 runs of
# 28x3, 10x10 and 3x3. The other (change) variables are compared and reported but
# have no bound, as gtap6.
TOL_POINTS = p6.TOL_POINTS
TOL_REL = 1e-5
TOL_VALUES = p6.TOL_VALUES
TOL_WELFARE = 1e-6

# qiw(sgp,MOR) in the five FTA runs: a Divisia sum along the shock path, and
# the step error is ours. At Richardson 8/16 it is 1.15e-3 to 1.21e-3 points
# off (1.2e-5 relative); at 16/32 7e-5, but a run then takes 4.5 minutes, past
# the 3-minute Pyomo cap (ADR-0014). Held here to a bound of its own; the JAX
# port walks these runs in 16/32 steps and drops the exception (maintainer,
# 2026-12-05). The same step error shows, inside the tolerance, on
# qxw(btp,MOR) in the ml runs: 5.1e-4 points on mlnefetr at 4/8, 1.5e-4 at 8/16.
_QIW = p6.CellException(
    reference=None,
    bound=1.5e-3,
    why="Divisia step error at Richardson 8/16; 7e-5 at 16/32, on JAX",
)
CELL_EXCEPTIONS: dict[tuple[str, str, str, str], p6.CellException] = {
    ("gtapcour_28x3", e, "qiw", "(sgp,MOR)"): _QIW for e in STEPS_FTA
}


@dataclass
class RunGaps(p6.RunGaps):
    """gtap6's ``RunGaps`` judged by GTAPCOUR's tolerance: ``over`` keeps,
    per variable, the worst percent or Divisia cell past both ``TOL_POINTS``
    and ``TOL_REL``."""

    over: dict[str, p6.Gap] = field(default_factory=dict)

    def over_tolerance(self) -> list[str]:
        """Every percent or Divisia variable with a cell past both bounds,
        every welfare variable past ``TOL_WELFARE``, every value
        header past ``TOL_VALUES`` and every exception past its own bound, worst cell named; empty when the run is within the
        tolerance."""
        out = [
            f"{n}{g.cell}: {g.value:+.3e} points (ours {g.ours:.7g}, "
            f"reference {g.ref:.7g})"
            for n, g in self.over.items()
        ]
        out += [
            f"{h}{g.cell}: {g.value:+.3e} relative (ours {g.ours:.9g}, "
            f"reference {g.ref:.9g})"
            for h, g in self.values.items()
            if abs(g.value) > TOL_VALUES
        ]
        out += [
            f"{c} (exception): {g.value:+.3e} past its {bound:.1e} "
            f"(ours {g.ours:.7g}, reference {g.ref:.7g})"
            for c, (g, bound) in self.exceptions.items()
            if abs(g.value) > bound
        ]
        return out + self.over_welfare(TOL_WELFARE)


def steps_for(
    dataset: str | Path, experiment: str, backend: Literal["pyomo", "family"] = "pyomo"
) -> tuple[int, int]:
    if not isinstance(dataset, str):  # a folder: no recorded steps
        return DEFAULT_STEPS
    table = STEPS_FAMILY if backend == "family" else STEPS
    return table.get((dataset, experiment), DEFAULT_STEPS)


def richardson_run(
    dataset: str | Path,
    experiment: str,
    steps: tuple[int, int] | None = None,
    solver: Callable[[], Any] | None = None,
    backend: Literal["pyomo", "family"] = "pyomo",
    keep: Callable[[int, Any], None] | None = None,
    run: GTAPCOURRun | None = None,
) -> tuple[Result, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """Ours for one recorded run on ``backend``: the K and 2K paths combined
    by Richardson (``steps_for`` unless ``steps`` is given), gtap6's
    ``values`` (check-period values and their Richardson growth), and the
    updated ``CVR`` and ``SCAL`` (end-point levels of CV and SCALE).
    ``solver`` makes a fresh solver per path (the backend's default when
    None); ``keep(K, model)`` sees each path's model before it is freed.
    ``run`` (``cmf.read_cmf_run``) is the closure and shock of a dataset
    given as a folder."""
    from equilibria.templates.gtap6.recipe import (
        newton_family_relative,
        newton_relative,
    )
    from equilibria.templates.gtapcour.reports import path_states, results
    from equilibria.templates.gtapcour.template import run_exercise

    k, k2 = steps or steps_for(dataset, experiment, backend)
    if k2 != 2 * k:
        raise ValueError(f"Richardson needs (K, 2K) steps, got {(k, k2)}")
    make = solver or (
        newton_family_relative if backend == "family" else newton_relative
    )
    rs: list[Result] = []
    growth: list[dict[str, np.ndarray]] = []
    base: dict[str, np.ndarray] = {}
    cour: list[dict[str, np.ndarray]] = []
    for n in (k, k2):
        ex = run_exercise(dataset, experiment, steps=n, solver=make(),
                          backend=backend, run=run)  # fmt: skip
        if keep is not None:
            keep(n, ex.model)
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


# the Hermite path of the family backend (change gtapcour-hermite-path): every
# run of gtapcour_28x3 passes GEMSIM at 8 nodes
NODES = 8


def hermite_run(
    dataset: str | Path,
    experiment: str,
    nodes: int = NODES,
    solver: Callable[[], Any] | None = None,
    keep: Callable[[Any], None] | None = None,
    run: GTAPCOURRun | None = None,
) -> tuple[Result, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """Ours for one recorded run on the family backend, as ``richardson_run``
    returns it, from one path of ``nodes`` steps: each step started from the
    steps before it (``extrapolate_from_priors``), the row sizes of the first
    solve kept (``newton_family_relative(sizes="first")``), the reports on the
    Hermite path through the nodes (``gtap6.hermite.hermite_results``).
    ``solver`` makes the solver (that one by default); ``keep(model)`` sees
    the path's model before it is freed."""
    from equilibria.templates.gtap6.hermite import MIN_INTERVALS, hermite_results
    from equilibria.templates.gtap6.recipe import newton_family_relative
    from equilibria.templates.gtapcour.reports import path_states, results
    from equilibria.templates.gtapcour.template import run_exercise

    if nodes < MIN_INTERVALS:
        raise ValueError(f"a Hermite path needs {MIN_INTERVALS} nodes, got {nodes}")
    make = solver or (lambda: newton_family_relative(sizes="first"))
    ex = run_exercise(dataset, experiment, steps=nodes, solver=make(),
                      backend="family", run=run, extrapolate=True)  # fmt: skip
    if keep is not None:
        keep(ex.model)
    cal = ex.template.calibration()
    states = path_states(ex.model, cal)
    del ex
    gc.collect()
    ours, fixed = hermite_results(states, cal, results)
    first, last = fixed[0], fixed[-1]
    values = {h: (np.array(p6._STATE_OF[h](first)), p6.value_growth(first, last)[h])
              for h in p6.VALUE_HEADERS}  # fmt: skip
    ends = {"CVR": last.CV, "SCAL": last.SCALE}
    return ours, values, ends


def read_reference(folder: Path) -> dict[str, tuple[list, np.ndarray]]:
    """``{variable: (set elements per axis, array)}`` of ``folder/sl4dump.har``,
    by the header's long name (gtap6's ``read_reference`` on any folder)."""
    out = {}
    for key, h in read_har(folder / "sl4dump.har").items():
        if not key.isdigit():
            continue
        sets = [tuple(str(e).strip() for e in s) for s in (h.set_elements or [])]
        out[str(h.long_name).split()[0]] = (sets, np.asarray(h.array, dtype=np.float64))
    return out


def compare_run(ours: Result, data: Any, dataset: str | Path, experiment: str,
                values: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                ends: dict[str, np.ndarray] | None = None,
                exceptions: dict[tuple[str | Path, str, str, str], p6.CellException] | None = None,
                reference: Path | None = None,
                zero_below: dict[str, float] | None = None,
                ) -> RunGaps:  # fmt: skip
    """Every cell of every variable against the run's reference
    (``cmf.reference_run``: gtapcour.exe at 20-40-60, or the 40-80-120 records of the
    FTA runs), as gtap6's ``compare_run`` does it: zero-data cells excluded
    and counted, a NaN gap raises, every reference variable must be ours.
    ``values`` (gtap6's 24 headers) and ``ends`` (``CVR``, ``SCAL``) are
    compared against ``updated.har`` as relative gaps; a Cournot cell whose base value is below its
    ``zero_below`` bound (by header) is a zero and is skipped. The cells of
    ``exceptions`` (default ``CELL_EXCEPTIONS``) of this run go to
    ``RunGaps.exceptions``, a value cell named by header and index tuple
    (its bound relative); an exception that names no compared cell raises.
    ``reference`` is the folder of ``sl4dump.har`` and ``updated.har`` of a
    dataset given as a folder."""
    if reference is None and not isinstance(dataset, str):
        raise ValueError(f"{dataset}: a dataset folder needs its reference folder")
    folder = reference_run(str(dataset), experiment) if reference is None else reference
    ref = read_reference(folder)
    gaps = RunGaps(str(dataset), experiment)
    table = CELL_EXCEPTIONS if exceptions is None else exceptions
    mine_exc = {(v, c): e for (ds, ex, v, c), e in table.items()
                if ds == dataset and ex == experiment}  # fmt: skip
    missing = set(ref) - set(ours)
    if missing:
        raise ValueError(f"{dataset}/{experiment}: not mapped {sorted(missing)}")
    dead = p6.dead_cells(data)
    for name, (sets, x) in ref.items():
        p6._check_order(name, sets, data)
        kind, raw = ours[name]
        mine = percent(kind, np.asarray(raw, dtype=float))
        if mine.shape != x.shape and mine.size == 1:
            mine = np.broadcast_to(mine.reshape(()), x.shape)
        if mine.shape != x.shape:
            raise ValueError(f"{name}: ours {mine.shape}, reference {x.shape}")
        mask = dead.get(name, np.zeros(x.shape, dtype=bool))
        vg = p6.VarGap(kind=kind)
        lvl = ours.levels.get(name)
        scale = float(np.abs(x).max()) if x.size else 0.0
        income = p6.cell_income(sets, x.shape, data) if p6.is_welfare(name) else None
        for idx in np.ndindex(x.shape):
            if mask[idx]:
                vg.excluded += 1
                continue
            label = "(" + ",".join(sets[k][i] for k, i in enumerate(idx)
                                   if k < len(sets)) + ")"  # fmt: skip
            o, r = float(mine[idx]), float(x[idx])
            exc = mine_exc.pop((name, label), None)
            if exc is not None:
                r = r if exc.reference is None else exc.reference
                g = p6.Gap()
                g.offer(o - r, label, o, r)
                gaps.exceptions[f"{name}{label}"] = (g, exc.bound)
                vg.compared += 1
                continue
            vg.points.offer(o - r, label, o, r)
            if income is not None:
                vg.share.offer((o - r) / float(income[idx]), label, o, r)
            if kind == "chg":
                base = (
                    float(np.broadcast_to(lvl, x.shape)[idx])
                    if lvl is not None
                    else 0.0
                )
                level = base + r
                rel = (o - r) / abs(level) if level else 0.0
            elif kind == "lin":
                rel = (o - r) / scale if scale else 0.0
            else:
                rel = (1 + o / 100) / (1 + r / 100) - 1
            vg.rel.offer(rel, label, o, r)
            vg.compared += 1
            if (
                kind in ("pct", "div")
                and abs(o - r) > TOL_POINTS
                and abs(rel) > TOL_REL
            ):
                gaps.over.setdefault(name, p6.Gap()).offer(o - r, label, o, r)
        gaps.by_var[name] = vg
    upd = read_har(folder / "updated.har")
    if values is not None:
        for h in p6.VALUE_HEADERS:
            base, growth = values[h]
            new = np.asarray(upd[h].array, dtype=np.float64)
            if h == "VIWS":  # gtap6's Exception 2: the updated identity
                new = (np.asarray(upd["VXWD"].array, dtype=np.float64)
                       + np.asarray(upd["VTWR"].array, dtype=np.float64).sum(axis=0))  # fmt: skip
            g = p6.Gap()
            for idx in np.ndindex(new.shape):
                b = float(np.asarray(base)[idx])
                if b == 0.0:
                    continue
                o = b * math.exp(float(growth[idx]) / 100.0)
                rel = (o - float(new[idx])) / float(new[idx])
                exc = mine_exc.pop((h, str(idx)), None)
                if exc is not None:  # its bound is relative, as TOL_VALUES
                    eg = p6.Gap()
                    eg.offer(rel, str(idx), o, float(new[idx]))
                    gaps.exceptions[f"{h}{idx}"] = (eg, exc.bound)
                    continue
                g.offer(rel, str(idx), o, float(new[idx]))
            gaps.values[h] = g
    if ends is not None:
        for h in COURNOT_VALUES:
            new = np.asarray(upd[h].array, dtype=np.float64)
            start = data.cvr if h == "CVR" else data.scal
            floor = (zero_below or {}).get(h, 0.0)
            g = p6.Gap()
            for idx in np.ndindex(new.shape):
                if abs(float(start[idx])) < floor:
                    continue
                o, r = float(ends[h][idx]), float(new[idx])
                g.offer((o - r) / r if r else o - r, str(idx), o, r)
            gaps.values[h] = g
    if mine_exc:
        raise ValueError(
            f"{dataset}/{experiment}: exceptions on no cell {sorted(mine_exc)}"
        )
    return gaps

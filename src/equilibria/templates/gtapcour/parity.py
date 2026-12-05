"""GTAPCOUR against GEMSIM, cell by cell: gtap6's comparison
(``gtap6.parity.compare_run``) over GTAPCOUR's reports.

The reference of a run (``cmf.reference_run``: GEMSIM 20-40-60, or RunGTAP's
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
the measurement.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6 import parity as p6
from equilibria.templates.gtap6.reports import Result, percent, richardson
from equilibria.templates.gtapcour.cmf import reference_run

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


def compare_run(ours: Result, data: Any, dataset: str, experiment: str,
                values: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                ends: dict[str, np.ndarray] | None = None) -> p6.RunGaps:  # fmt: skip
    """Every cell of every variable against the run's reference
    (``cmf.reference_run``: GEMSIM 20-40-60, or the 40-80-120 records of the
    FTA runs), as gtap6's ``compare_run`` does it: zero-data cells excluded
    and counted, a NaN gap raises, every reference variable must be ours.
    ``values`` (gtap6's 24 headers) and ``ends`` (``CVR``, ``SCAL``) are
    compared against ``updated.har`` as relative gaps."""
    folder = reference_run(dataset, experiment)
    ref = read_reference(folder)
    gaps = p6.RunGaps(dataset, experiment)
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
        for idx in np.ndindex(x.shape):
            if mask[idx]:
                vg.excluded += 1
                continue
            label = "(" + ",".join(sets[k][i] for k, i in enumerate(idx)
                                   if k < len(sets)) + ")"  # fmt: skip
            o, r = float(mine[idx]), float(x[idx])
            vg.points.offer(o - r, label, o, r)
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
                g.offer((o - float(new[idx])) / float(new[idx]), str(idx), o,
                        float(new[idx]))  # fmt: skip
            gaps.values[h] = g
    if ends is not None:
        for h in COURNOT_VALUES:
            new = np.asarray(upd[h].array, dtype=np.float64)
            g = p6.Gap()
            for idx in np.ndindex(new.shape):
                o, r = float(ends[h][idx]), float(new[idx])
                g.offer((o - r) / r if r else o - r, str(idx), o, r)
            gaps.values[h] = g
    return gaps

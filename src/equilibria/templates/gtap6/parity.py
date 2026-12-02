"""GTAP 6.2 against GEMSIM, cell by cell (design, "Comparison with GEMSIM").

The reference of a run is its ``sl4dump.har`` (one header per TABLO variable,
named by its long name since ``coeff_name`` is cut at 12 characters; the
cumulative percent change of every cell, ``(change)`` variables as changes)
and its ``updated.har`` (the 25 values after the shock). Ours is ``reports``
over the solved path, two path lengths combined by Richardson; the base is
our own solved ``check`` period. A cell whose base **data** is 0 (a dead flow,
or a price of nothing: ``VFM``, ``VVA``, ``VDFM``... = 0) is not compared and
is counted. No tolerance here: the maintainer sets it after the measurement.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.sources import reference
from equilibria.templates.gtap6.calibration import SCALE
from equilibria.templates.gtap6.data import Gtap6Data
from equilibria.templates.gtap6.reports import Result, State, percent

# TABLO variables not compared yet, with why
PENDING: dict[str, str] = {}


def dead_cells(d: Gtap6Data) -> dict[str, np.ndarray]:
    """Per TABLO variable, the cells with zero base data (True: excluded)."""
    vfa = d.vdfa + d.vifa
    vva = d.evfa.sum(axis=0)
    ws = [d.endw.index(e) for e in d.endws]
    out = {
        "qfe": d.vfm == 0, "pfe": d.vfm == 0,
        "pmes": d.vfm[ws] == 0, "qoes": d.vfm[ws] == 0,
        "pva": vva == 0, "qva": vva == 0,
        "pf": vfa == 0, "qf": vfa == 0,
        "pfd": d.vdfm == 0, "qfd": d.vdfm == 0, "pfm": d.vifm == 0, "qfm": d.vifm == 0,
        "pgd": d.vdgm == 0, "qgd": d.vdgm == 0, "pgm": d.vigm == 0, "qgm": d.vigm == 0,
        "ppd": d.vdpm == 0, "qpd": d.vdpm == 0, "ppm": d.vipm == 0, "qpm": d.vipm == 0,
        "pg": d.vdga + d.viga == 0, "qg": d.vdga + d.viga == 0,
        "pp": d.vdpa + d.vipa == 0, "qp": d.vdpa + d.vipa == 0,
        "qxs": d.vxmd == 0, "qtmfsd": d.vtwr == 0, "qst": d.vst == 0,
    }  # fmt: skip
    return out


@dataclass
class Gap:
    """The worst cell of one metric: value, TABLO cell, ours, reference."""

    value: float = 0.0
    cell: str = ""
    ours: float = float("nan")
    ref: float = float("nan")

    def offer(self, value: float, cell: str, ours: float, ref: float) -> None:
        """Keep the cell if its gap is the largest so far; a NaN gap raises
        (``abs(nan) > x`` is False, so it would otherwise pass unseen)."""
        if math.isnan(value):
            raise ValueError(f"{cell}: the gap is NaN (ours {ours}, reference {ref})")
        if abs(value) > abs(self.value) or not self.cell:
            self.value, self.cell, self.ours, self.ref = value, cell, ours, ref


@dataclass
class VarGap:
    kind: str
    points: Gap = field(default_factory=Gap)
    rel: Gap = field(default_factory=Gap)
    compared: int = 0
    excluded: int = 0


@dataclass
class RunGaps:
    dataset: str
    experiment: str
    by_var: dict[str, VarGap] = field(default_factory=dict)
    values: dict[str, Gap] = field(default_factory=dict)  # updated.har, relative
    pending: list[str] = field(default_factory=list)

    def worst(self, kinds: tuple[str, ...], metric: str = "points") -> Gap:
        g = Gap()
        for name, v in self.by_var.items():
            if v.kind in kinds and v.compared:
                w = getattr(v, metric)
                g.offer(w.value, f"{name}{w.cell}", w.ours, w.ref)
        return g

    def worst_value(self) -> Gap:
        g = Gap()
        for name, v in self.values.items():
            g.offer(v.value, f"{name}{v.cell}", v.ours, v.ref)
        return g

    @property
    def excluded(self) -> dict[str, int]:
        return {n: v.excluded for n, v in self.by_var.items() if v.excluded}


def read_reference(dataset: str, experiment: str) -> dict[str, tuple[list, np.ndarray]]:
    """``{variable (TABLO case): (set elements per axis, array)}``."""
    path = reference(dataset, "gemsim", experiment=experiment) / "sl4dump.har"
    out = {}
    for key, h in read_har(path).items():
        if not key.isdigit():
            continue
        name = str(h.long_name).split()[0]
        sets = [tuple(str(e).strip() for e in s) for s in (h.set_elements or [])]
        out[name] = (sets, np.asarray(h.array, dtype=np.float64))
    return out


def _check_order(name: str, sets: list, d: Gtap6Data) -> None:
    """Our arrays use the TABLO's set orders; the reference must too."""
    known = {k: tuple(e.lower() for e in v) for k, v in d.sets().items()}
    for axis in sets:
        low = tuple(e.lower() for e in axis)
        if low not in known.values():
            raise ValueError(f"{name}: reference axis {axis} is not a set of the data")


def compare_run(ours: Result, d: Gtap6Data, dataset: str, experiment: str,
                values: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> RunGaps:  # fmt: skip
    """Every cell of every mapped variable against the run's ``sl4dump.har``
    (and ``updated.har`` when ``values`` gives ``{header: (base, growth)}``)."""
    ref = read_reference(dataset, experiment)
    gaps = RunGaps(dataset, experiment)
    missing = set(ref) - set(ours) - set(PENDING)
    if missing:
        raise ValueError(f"{dataset}/{experiment}: not mapped {sorted(missing)}")
    dead = dead_cells(d)
    for name, (sets, x) in ref.items():
        if name in PENDING:
            gaps.pending.append(name)
            continue
        _check_order(name, sets, d)
        kind, raw = ours[name]
        mine = percent(kind, np.asarray(raw, dtype=float))
        if mine.shape != x.shape:
            mine = np.broadcast_to(mine, x.shape) if mine.size == 1 else mine
        if mine.shape != x.shape:
            raise ValueError(f"{name}: ours {mine.shape}, reference {x.shape}")
        mask = dead.get(name, np.zeros(x.shape, dtype=bool))
        vg = VarGap(kind=kind)
        lvl = ours.levels.get(name)
        scale = float(np.abs(x).max()) if x.size else 0.0
        for idx in np.ndindex(x.shape):
            if mask[idx]:
                vg.excluded += 1
                continue
            label = (
                "("
                + ",".join(sets[k][i] for k, i in enumerate(idx) if k < len(sets))
                + ")"
            )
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
            elif kind == "lin":  # no level: scaled by the variable's largest cell
                rel = (o - r) / scale if scale else 0.0
            else:
                rel = (1 + o / 100) / (1 + r / 100) - 1
            vg.rel.offer(rel, label, o, r)
            vg.compared += 1
        gaps.by_var[name] = vg
    if values is not None:
        _compare_values(values, dataset, experiment, gaps)
    return gaps


VALUE_HEADERS: tuple[str, ...] = (
    "SAVE", "VDGA", "VDGM", "VIGA", "VIGM", "VDPA", "VDPM", "VIPA", "VIPM", "EVOA",
    "EVFA", "VDFA", "VIFA", "VFM", "VIFM", "VDFM", "VDEP", "VIMS", "VIWS", "VXWD",
    "VXMD", "VST", "VKB", "VTWR",
)  # fmt: skip
_STATE_OF: dict[str, Callable[[State], np.ndarray]] = {
    "SAVE": lambda s: s.save, "VDGA": lambda s: s.vdga, "VDGM": lambda s: s.vdgm,
    "VIGA": lambda s: s.viga, "VIGM": lambda s: s.vigm, "VDPA": lambda s: s.vdpa,
    "VDPM": lambda s: s.vdpm, "VIPA": lambda s: s.vipa, "VIPM": lambda s: s.vipm,
    "EVOA": lambda s: s.evoa, "EVFA": lambda s: s.evfa, "VDFA": lambda s: s.vdfa,
    "VIFA": lambda s: s.vifa, "VFM": lambda s: s.vfm, "VIFM": lambda s: s.vifm,
    "VDFM": lambda s: s.vdfm, "VDEP": lambda s: s.vdep, "VIMS": lambda s: s.vims,
    "VIWS": lambda s: s.viws, "VXWD": lambda s: s.vxwd, "VXMD": lambda s: s.vxmd,
    "VST": lambda s: s.vst, "VKB": lambda s: s.vkb, "VTWR": lambda s: s.vtmfsd,
}  # fmt: skip


def value_growth(s0: State, sk: State) -> dict[str, np.ndarray]:
    """``100 ln(V_K/V_0)`` of every ``updated.har`` value (0 where V_0 = 0)."""
    from equilibria.templates.gtap6.reports import lnr

    return {h: lnr(_STATE_OF[h](sk), _STATE_OF[h](s0)) for h in VALUE_HEADERS}


def _compare_values(values: dict[str, tuple[np.ndarray, np.ndarray]], dataset: str,
                    experiment: str, gaps: RunGaps) -> None:  # fmt: skip
    path = reference(dataset, "gemsim", experiment=experiment) / "updated.har"
    upd = read_har(path, select_headers=list(VALUE_HEADERS))
    for h in VALUE_HEADERS:
        base, growth = values[h]
        new = np.asarray(upd[h].array, dtype=np.float64)
        g = Gap()
        for idx in np.ndindex(new.shape):
            b = float(np.asarray(base)[idx])
            if b == 0.0:
                continue
            o = b * math.exp(float(growth[idx]) / 100.0)
            g.offer(
                (o - float(new[idx])) / float(new[idx]), str(idx), o, float(new[idx])
            )
        gaps.values[h] = g


def path_states(m: Any, cal: Any) -> list[State]:
    """The solved path of a run: ``check``, then the shock periods in order."""
    from equilibria.templates.gtap6.reports import read_state

    names = [p for p in m.periods if p == "check" or p.startswith("step_")]
    return [read_state(m, p, cal) for p in names]


def richardson_run(
    dataset: str,
    experiment: str,
    steps: tuple[int, int] = (2, 4),
    solver: Callable[[], Any] | None = None,
) -> tuple[Result, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Ours for one recorded run, ready for ``compare_run``: the ``K`` and
    ``2K`` paths combined by Richardson, and ``values`` (the check-period
    value coefficients with their Richardson growth). The paths run one
    after the other and only their reports are kept, so the ``K`` path's
    model is freed before the ``2K`` path is built. ``solver`` makes a fresh
    solver per path (default ``newton_relative``)."""
    import gc

    from equilibria.templates.gtap6.recipe import newton_relative
    from equilibria.templates.gtap6.reports import results, richardson
    from equilibria.templates.gtap6.template import run_exercise

    make = solver or newton_relative
    rs: list[Result] = []
    growth: list[dict[str, np.ndarray]] = []
    base: dict[str, np.ndarray] = {}
    for k in steps:
        ex = run_exercise(dataset, experiment, steps=k, solver=make())
        cal = ex.template.calibration()
        states = path_states(ex.model, cal)
        rs.append(results(states, cal))
        growth.append(value_growth(states[0], states[-1]))
        base = {h: np.array(_STATE_OF[h](states[0])) for h in VALUE_HEADERS}
        del ex, states
        gc.collect()
    values = {h: (base[h], (4.0 * growth[1][h] - growth[0][h]) / 3.0)
              for h in VALUE_HEADERS}  # fmt: skip
    return richardson(rs[0], rs[1]), values


_ = (SCALE, Path)

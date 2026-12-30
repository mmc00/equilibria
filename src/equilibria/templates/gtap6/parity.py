"""GTAP 6.2 against GEMSIM, cell by cell (design, "Comparison with GEMSIM").

The reference of a run is its ``sl4dump.har`` (one header per TABLO variable,
named by its long name since ``coeff_name`` is cut at 12 characters; the
cumulative percent change of every cell, ``(change)`` variables as changes)
and its ``updated.har`` (the 25 values after the shock). Ours is ``reports``
over the solved path, two path lengths combined by Richardson; the base is
our own solved ``check`` period. A cell whose base **data** is 0 (a dead flow,
or a price of nothing: ``VFM``, ``VVA``, ``VDFM``... = 0) is not compared and
is counted. The tolerance (``TOL_POINTS``, ``TOL_VALUES``), its documented
exceptions (``CELL_EXCEPTIONS``, ``value_identity_cells``) and the rule for a
finer GEMSIM step path (``cmf.REFERENCE_STEPS``, empty since MAR-358) are the
maintainer's, set after the 30-run measurement (design, Decision 3).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6.calibration import SCALE
from equilibria.templates.gtap6.cmf import gemsim_run
from equilibria.templates.gtap6.data import GTAP6Data
from equilibria.templates.gtap6.reports import Result, State, percent
from equilibria.templates.gtap6.updated import STATE_OF as _STATE_OF
from equilibria.templates.gtap6.updated import VALUE_HEADERS

# TABLO variables not compared yet, with why
PENDING: dict[str, str] = {}
# variables of RunGTAP's CORRSENS add-on, in its sl4dump.har and not in GTAP 6.2
CORRSENS_ADDON = frozenset({"COVERR_A", "COV_AOALL2", "COV_ESUBD2", "delunitysens"})

# The tolerance (maintainer, 2026-12-03, after the 30-run measurement at
# 11388ce2: specs/templates/gtap6/changes/archive/
# 2026-12-03-gtap6-levels-template/measurement.md). Every compared
# cell of a percent or Divisia variable within 1e-4 percentage points of
# sl4dump.har (as SIMPLE); measured on the GTAP 11 data (before MAR-326): worst
# 1.67e-5 on 3x3 and 10x7, 7.3e-6 on 20x41 outside the tariff runs. Every
# updated.har value within 1e-5 relative: measured worst 3.5e-6 on 10x7 (GTAP 11),
# the float32 noise of the HAR (a float32 holds 7 figures). Not to be loosened for a run: the exceptions below are cell
# by cell. The welfare variables (``is_welfare``) are judged by TOL_WELFARE; the
# other (change) variables are compared and reported but have no bound yet (the
# maintainer sets it).
TOL_POINTS = 1e-4
TOL_VALUES = 1e-5
# A welfare cell (EV, EV_ALT, CNT*, WEV, WEV_ALT) within 1e-7 of its region's base
# income (maintainer, 2026-12-30). Measured worst 1.2e-8 (EV(USA), prod_unemp) on
# the 20 runs of 3x3 and 10x7, Pyomo and JAX alike where both ran.
TOL_WELFARE = 1e-7


@dataclass(frozen=True)
class CellException:
    """One cell held to something other than the recorded reference at
    ``TOL_POINTS``: GEMSIM's value from a finer step path (``reference``,
    still at ``TOL_POINTS``), or, where no finer run is recorded, a bound of
    its own (``bound``, points against the recorded reference)."""

    reference: float | None
    bound: float
    why: str


# Cells held to something other than their run's reference at TOL_POINTS.
# Exception 1 (two cells of the GTAP 11 gtap6_20x41 tariff runs, GEMSIM's Gragg
# 2-4-6 accuracy) is gone: those runs were compared against GEMSIM's 20-40-60
# runs instead, and they went with the GTAP 11 data (MAR-358: gtap6_20x41 has no
# GEMSIM run on GTAP 10A).
#
# Exception 3 (maintainer, 2026-12-19, MAR-356). qfd(Textiles,Crops,JPN) in
# gtap6_10x7's tariff_unemp (GTAP 10A) is off the recorded reference by
# 1.346e-4 points. Cause: the reference program's own accuracy (CORRSENS
# gtap.exe, Gragg 2-4-6) on a cell near zero, the same kind as Exception 1.
# Evidence: (a) the reference moves onto ours as the steps grow; scratch reruns
# of the same .cmf on the VM give 2-4-6 (recorded) -1.8429830e-04, 4-8-16
# -4.9713119e-05, 8-16-32 -4.9721853e-05, 16-32-64 -4.9714443e-05; (b) ours is
# step- and solver-stable: -4.9705712e-05 (Newton, Richardson K=2/4),
# -4.9705770e-05 (Newton K=4/8, reltol 1e-12), -4.9705771e-05 (IPOPT, tol
# 1e-12). The finest reference is within 8.7e-9 points of ours. The cell is
# held to the 16-32-64 value at TOL_POINTS (base flow VDFA 23.0).
_TEXTILES = "qfd(Textiles,Crops,JPN): CORRSENS's Gragg 2-4-6 accuracy (16-32-64 value)"
CELL_EXCEPTIONS: dict[tuple[str, str, str, str], CellException] = {
    ("gtap6_10x7", "tariff_unemp", "qfd", "(Textiles,Crops,JPN)"):
        CellException(reference=-4.9714443e-05, bound=TOL_POINTS, why=_TEXTILES),
}  # fmt: skip


def viws_identity_gap(d: GTAP6Data) -> np.ndarray:
    """``(VXWD + sum_m VTWR - VIWS) / VIWS`` of the base data (0 where VIWS is
    0): the TABLO's identity VIWS = VXWD + margins, which the levels model
    enforces and the HAR need not hold."""
    ident = d.vxwd + d.vtwr.sum(axis=0)
    live = d.viws != 0
    return np.where(live, (ident - d.viws) / np.where(live, d.viws, 1.0), 0.0)


def value_identity_cells(d: GTAP6Data) -> np.ndarray:
    """Exception 2 (maintainer, 2026-12-03): every VIWS cell is compared
    against GEMSIM's updated ``VXWD + sum_m VTWR`` instead of its updated VIWS;
    these are the cells where that matters (counted, and pinned by a data
    test, ``test_viws_identity_in_the_data``). On GTAP 10A the gtap6_20x41
    basedata.har breaks VIWS = VXWD + sum_m VTWR by more than ``TOL_VALUES`` in
    4 cells and 3x3 and 10x7 in none; 20x41 has no GEMSIM run on GTAP 10A
    (MAR-358), so no compared run meets such a cell today. Our model enforces
    the identity, so our VIWS is the identity's; GEMSIM carries VIWS as given,
    so our updated VIWS misses its by the data's imbalance. The evidence was
    measured on the GTAP 11 gtap6_20x41 (61 broken cells, worst -9.41e-5; GEMSIM's
    numeraire run scaled VIWS uniformly, worst deviation 4.5e-7), where a cut-off
    on the data gap alone was not enough: a cell broken by 9.9e-6, under the cut,
    had ours off GEMSIM's VIWS by 1.05e-5 in all 8 non-tariff runs (f6a87c28).
    Every other header is compared against updated.har as it is."""
    return np.abs(viws_identity_gap(d)) > TOL_VALUES


def is_welfare(name: str) -> bool:
    """The EV, its decomposition (``CNT*``) and their world totals."""
    return name.startswith("CNT") or name in ("EV", "EV_ALT", "WEV", "WEV_ALT")


def cell_income(sets: list, shape: tuple[int, ...], d: GTAP6Data) -> np.ndarray:
    """Per cell of a welfare variable, the base regional income (millions of USD)
    its gap is a share of: its region's, the smaller one's in a cell of two
    regions, the world's in a cell of none."""
    income = sum(v.sum(axis=0) for v in (d.vdpa, d.vipa, d.vdga, d.viga)) + d.save
    reg = tuple(r.lower() for r in d.reg)
    out = np.full(shape, float(np.sum(income)))
    for k, axis in enumerate(sets):
        if tuple(e.lower() for e in axis) == reg:
            by_axis = [1] * len(shape)
            by_axis[k] = len(reg)
            out = np.minimum(out, np.reshape(income, by_axis))
    return out


def dead_cells(d: GTAP6Data) -> dict[str, np.ndarray]:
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
    # welfare variables only: the gap as a share of regional income
    share: Gap = field(default_factory=Gap)
    compared: int = 0
    excluded: int = 0


@dataclass
class RunGaps:
    dataset: str
    experiment: str
    by_var: dict[str, VarGap] = field(default_factory=dict)
    values: dict[str, Gap] = field(default_factory=dict)  # updated.har, relative
    pending: list[str] = field(default_factory=list)
    # CELL_EXCEPTIONS of this run: "var(cell)" -> (points gap, its bound); kept
    # out of by_var's trackers
    exceptions: dict[str, tuple[Gap, float]] = field(default_factory=dict)
    # value headers -> cells compared against the updated identity (Exception 2)
    identity_cells: dict[str, int] = field(default_factory=dict)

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

    def over_welfare(self, bound: float = TOL_WELFARE) -> list[str]:
        """Every welfare variable with a cell past ``bound`` of its region's
        income, worst cell named."""
        return [
            f"{n}{v.share.cell}: {v.share.value:+.3e} of regional income "
            f"(ours {v.share.ours:.7g}, reference {v.share.ref:.7g})"
            for n, v in self.by_var.items()
            if abs(v.share.value) > bound
        ]

    def over_tolerance(self) -> list[str]:
        """Every percent or Divisia variable whose worst cell is past
        ``TOL_POINTS``, every welfare variable past ``TOL_WELFARE``, every
        value header past ``TOL_VALUES`` and every exception past its own
        bound, worst cell named; empty when the run is within the tolerance.
        The other (change) variables have no bound yet and are not judged."""
        out = [
            f"{n}{v.points.cell}: {v.points.value:+.3e} points "
            f"(ours {v.points.ours:.7g}, reference {v.points.ref:.7g})"
            for n, v in self.by_var.items()
            if v.kind in ("pct", "div") and abs(v.points.value) > TOL_POINTS
        ]
        out += [
            f"{h}{g.cell}: {g.value:+.3e} relative (ours {g.ours:.9g}, "
            f"reference {g.ref:.9g})"
            for h, g in self.values.items()
            if abs(g.value) > TOL_VALUES
        ]
        out += [
            f"{c} (exception): {g.value:+.3e} points past its {bound:.1e} "
            f"(ours {g.ours:.7g}, reference {g.ref:.7g})"
            for c, (g, bound) in self.exceptions.items()
            if abs(g.value) > bound
        ]
        return out + self.over_welfare()


def read_reference(dataset: str, experiment: str) -> dict[str, tuple[list, np.ndarray]]:
    """``{variable (TABLO case): (set elements per axis, array)}``."""
    path = gemsim_run(dataset, experiment) / "sl4dump.har"
    out = {}
    for key, h in read_har(path).items():
        if not key.isdigit():
            continue
        name = str(h.long_name).split()[0]
        if name in CORRSENS_ADDON:
            continue
        sets = [tuple(str(e).strip() for e in s) for s in (h.set_elements or [])]
        out[name] = (sets, np.asarray(h.array, dtype=np.float64))
    return out


def _check_order(name: str, sets: list, d: GTAP6Data) -> None:
    """Our arrays use the TABLO's set orders; the reference must too."""
    known = {k: tuple(e.lower() for e in v) for k, v in d.sets().items()}
    for axis in sets:
        low = tuple(e.lower() for e in axis)
        if low not in known.values():
            raise ValueError(f"{name}: reference axis {axis} is not a set of the data")


def compare_run(ours: Result, d: GTAP6Data, dataset: str, experiment: str,
                values: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                exceptions: dict[tuple[str, str, str, str], CellException] | None = None,
                ) -> RunGaps:  # fmt: skip
    """Every cell of every mapped variable against the run's ``sl4dump.har``
    (and ``updated.har`` when ``values`` gives ``{header: (base, growth)}``).
    The cells of ``exceptions`` (default ``CELL_EXCEPTIONS``) of this run go
    to ``RunGaps.exceptions`` instead of the trackers; an exception that names
    no compared cell raises."""
    ref = read_reference(dataset, experiment)
    gaps = RunGaps(dataset, experiment)
    table = CELL_EXCEPTIONS if exceptions is None else exceptions
    mine_exc = {(v, c): e for (ds, ex, v, c), e in table.items()
                if ds == dataset and ex == experiment}  # fmt: skip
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
        income = cell_income(sets, x.shape, d) if is_welfare(name) else None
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
            exc = mine_exc.pop((name, label), None)
            if exc is not None:
                r = r if exc.reference is None else exc.reference
                g = Gap()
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
            elif kind == "lin":  # no level: scaled by the variable's largest cell
                rel = (o - r) / scale if scale else 0.0
            else:
                rel = (1 + o / 100) / (1 + r / 100) - 1
            vg.rel.offer(rel, label, o, r)
            vg.compared += 1
        gaps.by_var[name] = vg
    if mine_exc:
        raise ValueError(
            f"{dataset}/{experiment}: exceptions on no cell {sorted(mine_exc)}"
        )
    if values is not None:
        _compare_values(values, d, dataset, experiment, gaps)
    return gaps


def value_growth(s0: State, sk: State) -> dict[str, np.ndarray]:
    """``100 ln(V_K/V_0)`` of every ``updated.har`` value (0 where V_0 = 0)."""
    from equilibria.templates.gtap6.reports import lnr

    return {h: lnr(_STATE_OF[h](sk), _STATE_OF[h](s0)) for h in VALUE_HEADERS}


def _compare_values(values: dict[str, tuple[np.ndarray, np.ndarray]], d: GTAP6Data,
                    dataset: str, experiment: str, gaps: RunGaps) -> None:  # fmt: skip
    path = gemsim_run(dataset, experiment) / "updated.har"
    upd = read_har(path, select_headers=list(VALUE_HEADERS))
    for h in VALUE_HEADERS:
        base, growth = values[h]
        new = np.asarray(upd[h].array, dtype=np.float64)
        if h == "VIWS":  # Exception 2: every cell against the updated identity
            # (a threshold on the data gap missed a GTAP 11 20x41 cell: data off
            # by 9.9e-6, under TOL_VALUES, ours off GEMSIM's VIWS by 1.05e-5)
            new = (np.asarray(upd["VXWD"].array, dtype=np.float64)
                   + np.asarray(upd["VTWR"].array, dtype=np.float64).sum(axis=0))  # fmt: skip
            gaps.identity_cells[h] = int(value_identity_cells(d).sum())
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
    backend: Literal["pyomo", "family"] = "pyomo",
    keep: Callable[[int, Any], None] | None = None,
) -> tuple[Result, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Ours for one recorded run, ready for ``compare_run``: the ``K`` and
    ``2K`` paths combined by Richardson, and ``values`` (the check-period
    value coefficients with their Richardson growth). The paths run one
    after the other and only their reports are kept, so the ``K`` path's
    model is freed before the ``2K`` path is built. ``solver`` makes a fresh
    solver per path (default ``newton_relative``, on the family ``backend``
    ``newton_family_relative``). Richardson's 4/3 needs
    the second path twice the first. ``keep(k, model)`` is called with each
    path's solved model before it is freed (to read its cells)."""
    import gc

    if steps[1] != 2 * steps[0]:
        raise ValueError(f"Richardson needs (K, 2K) steps, got {steps}")

    from equilibria.templates.gtap6.recipe import (
        newton_family_relative,
        newton_relative,
    )
    from equilibria.templates.gtap6.reports import results, richardson
    from equilibria.templates.gtap6.template import run_exercise

    make = solver or (
        newton_family_relative if backend == "family" else newton_relative
    )
    rs: list[Result] = []
    growth: list[dict[str, np.ndarray]] = []
    base: dict[str, np.ndarray] = {}
    for k in steps:
        ex = run_exercise(dataset, experiment, steps=k, solver=make(), backend=backend)
        if keep is not None:
            keep(k, ex.model)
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

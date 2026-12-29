"""One period's squared system and its Newton-TR solve on the family arrays.

``_period_system`` squares the staged arrays and builds the JAX system;
``_newton`` solves it with Newton-TR + MUMPS (``_NEWTON_TOL`` and ``_MUMPS_KEEP``
set around the call); ``RatioBorder`` borders it with world income for
``trade_balance="ratio"``. Moved here from the old family driver (PR 3d of
gtap-on-core): the core solver (``solver/newton_gtap``) uses them.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
from collections.abc import Mapping
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np

from equilibria.family.mp_arrays import MPArrays, Squared
from equilibria.family.phases import phase

if TYPE_CHECKING:  # run_setup imports ICNTL6_FAMILY from here
    from equilibria.family.run_setup import FamilyRun
ICNTL6_FAMILY = 7  # MUMPS ICNTL(6) on the family squared system (Pyomo keeps 0)
CODE_RESIDUAL = 1e-5  # code 1 needs ||F||_inf below this, as ``_ok_sr``


# code 1 also needs every row below this in its own size (``own_size_scales``). A wrong
# value of a tiny cell is off by 1e-2 or more, an ordinary solved shock by 1e-5 or less
# (a foreign saving near zero under capFlex), and that one must not move (MAR-370)
OWN_SIZE_RESIDUAL = 1e-3
# a cell smaller than this (1 dollar, for a value) is measured as if it were this big
OWN_SIZE_FLOOR = 1e-12
# a solve stops after this many iterations without |F| falling by a tenth. Of 81 logged
# solves that converged, the slowest (GTAP 10A 20x76, capFix) spent 35 to 39 that way;
# most of the 52 that did not converge spent 200 or more of their 300 (MAR-370)
STALL_ITERATIONS = 60


# (reltol, ftol) of the solve in progress; set by ``_solve_period_inner`` from the run
_NEWTON_TOL: ContextVar[tuple[float, float] | None] = ContextVar(
    "_NEWTON_TOL", default=None
)


# the run's ``mumps`` dict for the solve in progress; set with ``_NEWTON_TOL``
_MUMPS_KEEP: ContextVar[dict | None] = ContextVar("_MUMPS_KEEP", default=None)

LINSOLVE_ENV = "EQUILIBRIA_GTAP_TR_LINSOLVE"
_warned_no_mumps = False


def family_linsolve(env: Mapping[str, str] | None = None) -> str:
    """The family route's linear solver: ``EQUILIBRIA_GTAP_TR_LINSOLVE`` when set, else
    ``"mumps"`` when pymumps is installed with its compiled part (``DMumpsContext``)
    and ``"direct"`` (SuperLU) when not, with a WARNING once: SuperLU runs out of memory on the 20x41 (MAR-235). The Pyomo route
    keeps its own default (``"direct"``); the family one needs no variable (MAR-341)."""
    global _warned_no_mumps
    import importlib
    import importlib.util

    env = os.environ if env is None else env
    if env.get(LINSOLVE_ENV) is not None:
        return env[LINSOLVE_ENV].lower()
    if importlib.util.find_spec("mumps") is not None:
        try:
            mumps = importlib.import_module("mumps")
            if hasattr(mumps, "DMumpsContext"):
                return "mumps"
            why = "imports without DMumpsContext (its compiled part did not load)"
        except Exception as exc:  # noqa: BLE001 - any failure means: not usable
            why = f"does not import ({exc})"
    else:
        why = "is not installed"
    if not _warned_no_mumps:
        _warned_no_mumps = True
        logging.getLogger(__name__).warning(
            "family backend: pymumps %s, so Newton factorizes with SuperLU, which "
            "runs out of memory on large datasets (20x41); install it with: "
            "conda install -c conda-forge pymumps (equilibria doctor checks it)",
            why,
        )
    return "direct"


def release_free_memory() -> None:
    """Give the system back the memory already freed: glibc keeps it for itself and the
    solve asks for more on top (0.8 GB on a 40x50). Nothing to do elsewhere."""
    if sys.platform == "linux":
        with contextlib.suppress(OSError, AttributeError):  # a libc without it (musl)
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def own_size_scales(J: Any, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(col, row)``: factors that measure each cell and each row in its own size.

    ``col`` is the size of the cell at the start, for the cells under 1. ``row`` undoes
    the largest entry of the row of ``J`` (the Jacobian at ``x0``) times ``col``, when that
    is under 1. An export of 6 dollars is 6e-12 in the model's units: any value of it, even
    a negative one, leaves a residual far below the solver's absolute tolerance, and
    ``row * F`` shows it (MAR-370)."""
    size = np.abs(x0)
    col = np.where((size > 0) & (size < 1), np.maximum(size, OWN_SIZE_FLOOR), 1.0)
    m = J.tocsr()
    big = np.zeros(m.shape[0])
    entries = np.abs(m.data) * col[m.indices]
    np.maximum.at(big, np.repeat(np.arange(m.shape[0]), np.diff(m.indptr)), entries)
    return col, 1.0 / np.where(big > 0, np.minimum(big, 1.0), 1.0)


def _newton(
    ss: Any, sq: Squared, border: Any = None, order: Any = None
) -> tuple[Any, float, int]:
    """Newton-TR on the squared system: ``(NewtonResult, ||F||_inf, code)``.

    ``border`` (a :class:`RatioBorder`): the system bordered with the world-income
    unknown and its row (``trade_balance="ratio"``); ``res.x`` then ends with ``W``.

    The settings are read from the environment as the Pyomo path reads them (the
    ``NEWTON_MUMPS`` set); the family pairing is the system's own column order, and
    MUMPS runs with ICNTL(6)=7. ``code`` is 1 iff Newton succeeded and the residual of
    the squared system is below ``CODE_RESIDUAL`` (``_ok_sr``), else 2 as the Pyomo path.
    A point with a row above ``OWN_SIZE_RESIDUAL`` in its own size is solved further, in
    those sizes, and is code 2 if that does not converge.
    ``_NEWTON_TOL`` (the run's ``newton_tol``, set around the call) replaces the
    environment's two stopping tolerances. ``_MUMPS_KEEP`` (the run's ``mumps``, set
    the same way): a MUMPS analysis kept from the previous solve is reused when the
    pattern is the same."""
    from equilibria.solver.newton_tr import newton_tr

    linsolve = family_linsolve()
    lb, ub = sq.bounds()
    F, x0 = ss.F, np.asarray(ss.x0, dtype=float)
    J = lambda z: ss.J(z)  # noqa: E731 - looked up at the first Jacobian
    row_names, col_names = sq.row_names, sq.col_names
    if border is not None:
        lb, ub = np.append(lb, -np.inf), np.append(ub, np.inf)
        F, J, x0 = border.F, border.J, np.append(x0, border.w0)
        row_names = [*row_names, border.ROW]
        col_names = [*col_names, border.COL]
    lb[~np.isfinite(lb)] = -1e20  # as the Pyomo path
    ub[~np.isfinite(ub)] = 1e20
    n = len(x0)
    # the relative test needs RELTOL > 0, then fscale applies
    tol = _NEWTON_TOL.get()
    if tol is None:
        reltol, ftol = (
            float(os.environ.get("EQUILIBRIA_GTAP_TR_RELTOL", "0") or 0.0),
            None,
        )
    else:
        reltol, ftol = tol
    with phase("fscale"):
        fscale = ss.fscale() if reltol > 0.0 else None
    if fscale is not None and border is not None:
        fscale = np.append(fscale, border.fscale_row)

    def timed_F(z):
        with phase("newton_F"):
            return F(np.clip(z, lb, ub))

    def timed_J(z):
        with phase("newton_J"):
            out = J(np.clip(z, lb, ub))
        release_free_memory()  # what the matrix was made from, before it is factored
        return out

    def solve(f, jac, start, low, up, fscale, reltol, ftol):
        return newton_tr(
            f,
            jac,
            start,
            low,
            up,
            colperm=np.arange(n),  # row k is paired with column k
            fscale=fscale,
            reltol=reltol,
            ftol=ftol,
            icntl6=ICNTL6_FAMILY if linsolve == "mumps" else None,
            row_names=row_names,
            col_names=col_names,
            linsolve=linsolve,
            maxit=int(os.environ.get("EQUILIBRIA_GTAP_SCIPY_MAXITER", "300")),
            # GMIN lands on other entries under the family pairing than under Pyomo's
            # and moves weakly determined cells by ~1e-7: factor without it and
            # regularize only when MUMPS reports null pivots.
            gmin=float(os.environ.get("EQUILIBRIA_GTAP_GMIN", "0") or 0.0),
            gmin_policy="on_null_pivot",
            # analysed on the pattern alone (Pyomo's wrapper), ICNTL(6)=7 cannot use
            # the values and met a spurious null pivot on the 20x41 capFlex settle
            mumps_values_at_analysis=True,
            mumps_keep=_MUMPS_KEEP.get(),
            mumps_order=order if border is None and linsolve == "mumps" else None,
            stall=STALL_ITERATIONS,
        )

    release_free_memory()  # what the square and the system build are done with
    start = np.clip(x0, lb, ub)
    with phase("newton_other"):  # analysis, factor, solve and the TR logic
        res = solve(timed_F, timed_J, start, lb, ub, fscale, reltol, ftol)
    with phase("residual_check"):
        f = F(np.clip(res.x, lb, ub))
        resid = float(np.linalg.norm(f, np.inf))
    if not (bool(res.success) and resid < CODE_RESIDUAL):
        return res, resid, 2

    with phase("residual_check"):
        col, row = own_size_scales(J(start), start)
        own = np.abs(row * f)
    worst = int(own.argmax())
    if own[worst] < OWN_SIZE_RESIDUAL:
        return res, resid, 1
    import scipy.sparse as sp

    log = logging.getLogger(__name__)
    log.info(
        "%s is off by %.1e of its own size: solving on with tiny cells in their own size",
        row_names[worst],
        own[worst],
    )
    with phase("newton_other"):
        fine = solve(
            lambda z: row * timed_F(z * col),
            lambda z: (sp.diags(row) @ timed_J(z * col) @ sp.diags(col)).tocsr(),
            np.clip(res.x, lb, ub) / col,
            lb / col,
            ub / col,
            None,
            0.0,
            None,
        )
    fine.x = np.clip(np.asarray(fine.x) * col, lb, ub)
    fine.nit += res.nit
    if fine.step is not None:
        fine.step = fine.step * col
    with phase("residual_check"):
        f = F(fine.x)
        resid = float(np.linalg.norm(f, np.inf))
        own = np.abs(row * f)
    worst = int(own.argmax())
    # not ``fine.success``: Newton may stop short of its own, stricter, tolerance
    if resid < CODE_RESIDUAL and own[worst] < OWN_SIZE_RESIDUAL:
        return fine, resid, 1
    log.warning(
        "not solved: %s is off by %.1e of its own size, a cell too small for the "
        "solver's tolerance",
        row_names[worst],
        own[worst],
    )
    return fine, resid, 2


def _period_system(run: FamilyRun, mp1: MPArrays, period: str) -> tuple[Any, Any, Any]:
    """The square and system-build steps of ``_solve_period_inner`` on the recipe's
    arrays ``mp1``: ``(sq, mp_sq, ss)``."""
    from equilibria.family.cell_index import CellIndex
    from equilibria.family.overwrite_targets import anchor_targets
    from equilibria.family.prep_square import square
    from equilibria.family.squared_system import ArrayIncidence, SquaredSystem

    anchor_targets(run, mp1, period)  # @overwrite targets: to the check, in the shock
    _forget_other_periods(run, period)
    with phase("square"):
        if run.cell_index is None or not run.cell_index.fits(mp1):
            run.cell_index = CellIndex(mp1)
        if period not in run.adjacency:
            run.adjacency[period] = ArrayIncidence(
                run.backend, run.state, period, run.cross, store=run.records_dir
            )
        sq, mp_sq = square(
            mp1,
            period,
            params=run.params,
            closure=run.closure,
            incidence=run.adjacency[period],
            index=run.cell_index,
            exogenous=run.ref.exogenous,
            masks=run.masks,
            return_mp=True,
        )
    with phase("system_build"):
        ss = SquaredSystem.build(
            run.backend, run.state, mp_sq, period, sq, cross=run.cross
        )
    return sq, mp_sq, ss


def _forget_other_periods(run: Any, period: str) -> None:
    """Drop what only the solves of another period read: its adjacency, its compiled
    system and the MUMPS factors. A later solve of that period builds them again."""
    for p in [p for p in run.adjacency if p != period]:
        del run.adjacency[p]
        run.mumps.clear()
    if run.cell_index is not None:
        cache = run.cell_index.cache
        for key in list(cache):
            if (
                (key[0] == "system" and key[2][0] == "sp" and key[2][1] != period)
                or (key[0] in ("incidence", "build_sp") and key[2] != period)
                or (key[0] == "paired")
            ):
                if key[0] != "paired" or cache[key][0] not in run.adjacency.values():
                    del cache[key]


def world_income(mp: MPArrays, period: str) -> float:
    v = mp.vars["regy"]
    return float(sum(v.value[i] for i in np.flatnonzero(v.period == period)))


class RatioBorder:
    """GEMPACK ``del_tbalry(r) = 0`` inside the shock's Newton system. ``savf[r]`` of
    every non-residual region is held at ``savf_check[r] * W / W_check`` (``W`` = world
    income = ``sum(regy)``), the level form of ``INCOMEWLD * del_tbalry = TB * y - TBAL *
    ywld`` with ``del_tbalry = 0`` (gtapv7.tab, E_del_tbalry). ``W`` is one more unknown
    (the last), with its own row ``W - g.x = 0`` (``g`` the ``regy`` shock columns);
    ``F`` writes the savf targets of ``W`` into the system's fixed slots
    (``SquaredSystem.set_fixed``) before evaluating it. The Jacobian is bordered: ``[[J,
    v], [-g, 1]]``, ``v = dF/dW`` through the targets (finite difference, once, at the
    start). The solution is the fixed point the outer iterations of a plain solve at
    ``T(W)`` reach (tested), in one Newton solve."""

    ROW = "eq_ratio_world_income"
    COL = "ratio_world_income"

    def __init__(self, ss: Any, sq: Squared, chk: Mapping[str, float], w_chk: float):
        self.ss, self.chk, self.w_chk = ss, dict(chk), float(w_chk)
        g = np.fromiter(
            (c.startswith("regy[") and c.endswith(",shock]") for c in sq.col_names),
            dtype=bool,
            count=len(sq.col_names),
        )
        self.g_ix = np.flatnonzero(g)
        self.n = len(sq.col_names)
        x0 = np.asarray(ss.x0, dtype=float)
        self.w0 = float(x0[self.g_ix].sum())
        self.fscale_row = max(1.0, abs(self.w0))
        self._w: float | None = None
        f0 = self._F_at(x0, self.w0)
        d = 1e-6 * self.w_chk
        v = (self._F_at(x0, self.w0 + d) - f0) / d
        self._F_at(x0, self.w0)  # the slots back at the start
        self.v_rows = np.flatnonzero(v)
        self.v_vals = v[self.v_rows]

    def targets(self, w: float) -> dict[str, float]:
        """``{region: savf}`` at world income ``w``."""
        return {r: x * w / self.w_chk for r, x in self.chk.items()}

    def _set(self, w: float) -> None:
        if w != self._w:
            self.ss.set_fixed(
                "savf", {(r, "shock"): x for r, x in self.targets(w).items()}
            )
            self._w = w

    def _F_at(self, x: np.ndarray, w: float) -> np.ndarray:
        self._set(w)
        return self.ss.F(x)

    def F(self, z: np.ndarray) -> np.ndarray:
        x, w = z[:-1], float(z[-1])
        return np.append(self._F_at(x, w), w - x[self.g_ix].sum())

    def J(self, z: np.ndarray) -> Any:
        import scipy.sparse as sp

        self._set(float(z[-1]))
        r, c, d = self.ss.J_entries(z[:-1])
        n, ng, nv = self.n, len(self.g_ix), len(self.v_rows)
        rows = np.concatenate([r, self.v_rows, np.full(ng + 1, n)])
        cols = np.concatenate([c, np.full(nv, n), self.g_ix, [n]])
        data = np.concatenate([d, self.v_vals, -np.ones(ng), [1.0]])
        return sp.csr_matrix((data, (rows, cols)), shape=(n + 1, n + 1))

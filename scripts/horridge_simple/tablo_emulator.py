"""SIMPLE's linearised TABLO, solved step by step as GEMSIM does (an emulator).

The 20 equations of ``simple.tab`` are written here literally, as a sparse
linear system in the percent changes (``delB``: the ordinary change) whose
coefficients are read from the current data (USE, FACTOR); each Euler step
solves it for a slice of the shock and applies the TABLO's ``Update``
statements (``USE = p*x``, ``USE(c,dom,exp) = p*xexp``, ``FACTOR =
pfac*xfac``). Results are compounded over the steps and Richardson
extrapolated from three step counts (Euler: error a/N + b/N^2). The closure
and shocks come from the run's ``run.cmf`` (``cmf.read_cmf``), so it works on
the three datasets.

It is an independent check of the levels template (the reverse cross-injection):
it shares no code with the blocks, only the data reader and the cmf reader.

    uv run python scripts/horridge_simple/tablo_emulator.py horridge_simple/prod_mobcap

prints, for the run: the emulator against GEMSIM's ``sl4dump.har`` and against
our levels solution (``run_exercise``), worst cell and percentage points; and
the integrated linear residuals of our solution's path (``--path K``: K levels
solves along the shock, each step's log changes put into the TABLO equations
with the data at the step's midpoint).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from equilibria.templates.horridge_simple.cmf import read_cmf, run_cmf
from equilibria.templates.horridge_simple.data import SimpleData, load_simple


def _id01(v: np.ndarray) -> np.ndarray:
    return np.where(v == 0.0, 1.0, v)


@dataclass
class Layout:
    """Every TABLO variable's cells in one vector (row-major, TABLO order)."""

    data: SimpleData

    def __post_init__(self) -> None:
        d = self.data
        nc, nl, nf, nu = len(d.coms), len(d.locfin), len(d.facs), len(d.locusr)
        self.nc, self.nl, self.nf, self.nu = nc, nl, nf, nu
        self.shapes: dict[str, tuple[int, ...]] = {
            "delb": (), "xgdp": (), "wgdpinc": (), "wgdpexp": (), "phi": (),
            "xexp": (nc,), "fqexp": (nc,), "z": (nc,), "pfimp": (nc,),
            "wtot": (nl,), "ftot": (nl,), "xtot": (nl,), "ptot": (nl,),
            "xfac_i": (nf,), "ffac_i": (nf,), "p": (nc, 2), "xdem": (nc, 2),
            "pfac": (nf, nc), "pfac_f": (nc,), "xfac": (nf, nc), "afac": (nf, nc),
            "ffac": (nf, nc), "pcomp": (nc, nu), "xcomp": (nc, nu), "x": (nc, 2, nu),
        }  # fmt: skip
        self.offset: dict[str, int] = {}
        n = 0
        for name, shape in self.shapes.items():
            self.offset[name] = n
            n += int(np.prod(shape)) if shape else 1
        self.n = n
        sets = {"COM": d.coms, "IND": d.inds, "SRC": ("dom", "imp"), "FAC": d.facs,
                "LOCFIN": d.locfin, "LOCUSR": d.locusr}  # fmt: skip
        self.elements = {
            "xexp": ("COM",), "fqexp": ("COM",), "z": ("IND",), "pfimp": ("COM",),
            "wtot": ("LOCFIN",), "ftot": ("LOCFIN",), "xtot": ("LOCFIN",),
            "ptot": ("LOCFIN",), "xfac_i": ("FAC",), "ffac_i": ("FAC",),
            "p": ("COM", "SRC"), "xdem": ("COM", "SRC"), "pfac": ("FAC", "IND"),
            "pfac_f": ("IND",), "xfac": ("FAC", "IND"), "afac": ("FAC", "IND"),
            "ffac": ("FAC", "IND"), "pcomp": ("COM", "LOCUSR"),
            "xcomp": ("COM", "LOCUSR"), "x": ("COM", "SRC", "LOCUSR"),
        }  # fmt: skip
        self.sets = sets

    def col(self, name: str, *idx: np.ndarray | int) -> np.ndarray:
        shape = self.shapes[name]
        if not shape:
            return np.asarray(self.offset[name])
        return self.offset[name] + np.ravel_multi_index(
            tuple(np.asarray(i) for i in idx), shape
        )

    def cell(self, name: str, index: tuple[str, ...]) -> int:
        if not index:
            return self.offset[name]
        pos = [self.sets[s].index(e) for s, e in zip(self.elements[name], index, strict=True)]
        return int(self.col(name, *pos))

    def unpack(self, v: np.ndarray) -> dict[str, dict[tuple, float]]:
        out: dict[str, dict[tuple, float]] = {}
        for name, shape in self.shapes.items():
            if not shape:
                out[name] = {(): float(v[self.offset[name]])}
                continue
            block = v[self.offset[name] : self.offset[name] + int(np.prod(shape))]
            block = block.reshape(shape)
            names = [self.sets[s] for s in self.elements[name]]
            out[name] = {
                tuple(names[k][i] for k, i in enumerate(ix)): float(block[ix])
                for ix in np.ndindex(shape)
            }
        return out


class System:
    """The TABLO's equations at given data: ``A @ v = 0``."""

    def __init__(self, lay: Layout) -> None:
        self.lay = lay
        self.rows: list[np.ndarray] = []
        self.cols: list[np.ndarray] = []
        self.vals: list[np.ndarray] = []
        self.nrow = 0
        self.names: list[tuple[str, int]] = []  # (equation, first row)

    def eq(self, name: str, n: int) -> np.ndarray:
        r = np.arange(self.nrow, self.nrow + n)
        self.names.append((name, self.nrow))
        self.nrow += n
        return r

    def add(self, r: np.ndarray, c: np.ndarray, v: np.ndarray | float) -> None:
        r, c = np.broadcast_arrays(np.asarray(r), np.asarray(c))
        v = np.broadcast_to(np.asarray(v, dtype=float), r.shape)
        self.rows.append(r.ravel())
        self.cols.append(c.ravel())
        self.vals.append(v.ravel())

    def matrix(self) -> sp.csr_matrix:
        return sp.csr_matrix(
            (np.concatenate(self.vals), (np.concatenate(self.rows), np.concatenate(self.cols))),
            shape=(self.nrow, self.lay.n),
        )

    def equation_of(self, row: int) -> str:
        name = self.names[0][0]
        for n, first in self.names:
            if first > row:
                break
            name = n
        return name


def build(lay: Layout, use: np.ndarray, factor: np.ndarray, sigma: np.ndarray) -> System:
    """The 20 equations of simple.tab at data ``use`` (COM,SRC,USR) and
    ``factor`` (FAC,IND)."""
    nc, nl, nf, nu = lay.nc, lay.nl, lay.nf, lay.nu
    ni = nc
    s = System(lay)
    C, Ssrc, U, L, F = np.arange(nc), np.arange(2), np.arange(nu), np.arange(nl), np.arange(nf)
    use_l = use[:, :, :nu]  # local users
    use_exp = use[:, :, nu]  # (c, s)
    use_s = use.sum(axis=1)  # (c, USR)
    valadd = factor.sum(axis=0)  # (i,)
    costs = use_s[:, :nu].sum(axis=0)  # (LOCUSR,)
    costs[:ni] += valadd
    sales = use.sum(axis=2)  # (c, s)
    vgdp = valadd.sum()
    col = lay.col
    cc, uu = np.meshgrid(C, U, indexing="ij")

    # E_pcomp (c,u): ID01[USE_S]*pcomp = sum_s USE*p
    r = s.eq("E_pcomp", nc * nu).reshape(nc, nu)
    s.add(r, col("pcomp", cc, uu), _id01(use_s[:, :nu]))
    for k in Ssrc:
        s.add(r, col("p", cc, np.full_like(cc, k)), -use_l[:, k, :])
    # E_x (c,s,l): x = xcomp - SIGMA*(p - pcomp)
    r = s.eq("E_x", nc * 2 * nu).reshape(nc, 2, nu)
    c3, s3, u3 = np.meshgrid(C, Ssrc, U, indexing="ij")
    sig3 = sigma[c3]
    s.add(r, col("x", c3, s3, u3), 1.0)
    s.add(r, col("xcomp", c3, u3), -1.0)
    s.add(r, col("p", c3, s3), sig3)
    s.add(r, col("pcomp", c3, u3), -sig3)
    # E_pA (i in SEC): ID01[COSTS]*p(i,dom) = sum_c USE_S(c,i)*pcomp(c,i) + VALADD*pfac_f
    r = s.eq("E_pA", ni)
    s.add(r, col("p", C, np.zeros(ni, int)), _id01(costs[:ni]))
    ci, ii = np.meshgrid(C, np.arange(ni), indexing="ij")
    s.add(r[ii], col("pcomp", ci, ii), -use_s[:, :ni])
    s.add(r, col("pfac_f", C), -valadd)
    # E_pfac_f (i): ID01[VALADD]*pfac_f = sum_f FACTOR*(pfac + afac)
    r = s.eq("E_pfac_f", ni)
    s.add(r, col("pfac_f", C), _id01(valadd))
    ff, fi = np.meshgrid(F, np.arange(ni), indexing="ij")
    s.add(r[fi], col("pfac", ff, fi), -factor)
    s.add(r[fi], col("afac", ff, fi), -factor)
    # E_xfac (f,i): xfac = z + afac - 0.5*(pfac + afac - pfac_f)
    r = s.eq("E_xfac", nf * ni).reshape(nf, ni)
    s.add(r, col("xfac", ff, fi), 1.0)
    s.add(r, col("z", fi), -1.0)
    s.add(r, col("afac", ff, fi), -1.0 + 0.5)
    s.add(r, col("pfac", ff, fi), 0.5)
    s.add(r, col("pfac_f", fi), -0.5)
    # E_xcompA (c,i): xcomp(c,i) = z(i)
    r = s.eq("E_xcompA", nc * ni).reshape(nc, ni)
    s.add(r, col("xcomp", ci, ii), 1.0)
    s.add(r, col("z", ii), -1.0)
    # E_xcompB (c,l): xcomp + pcomp = wtot
    r = s.eq("E_xcompB", nc * nl).reshape(nc, nl)
    cl, ll = np.meshgrid(C, L, indexing="ij")
    s.add(r, col("xcomp", cl, ll + ni), 1.0)
    s.add(r, col("pcomp", cl, ll + ni), 1.0)
    s.add(r, col("wtot", ll), -1.0)
    # E_wtot (l): wtot = ftot + wgdpinc
    r = s.eq("E_wtot", nl)
    s.add(r, col("wtot", L), 1.0)
    s.add(r, col("ftot", L), -1.0)
    s.add(r, col("wgdpinc"), -1.0)
    # E_ptot (l): ID01[COSTS(l)]*ptot = sum_c USE_S(c,l)*pcomp(c,l)
    r = s.eq("E_ptot", nl)
    s.add(r, col("ptot", L), _id01(costs[ni:]))
    s.add(r[ll], col("pcomp", cl, ll + ni), -use_s[:, ni:nu])
    # E_xtot (l): xtot + ptot = wtot
    r = s.eq("E_xtot", nl)
    s.add(r, col("xtot", L), 1.0)
    s.add(r, col("ptot", L), 1.0)
    s.add(r, col("wtot", L), -1.0)
    # E_xexp (c): xexp = fqexp - 5*(p(c,dom) - phi)
    r = s.eq("E_xexp", nc)
    s.add(r, col("xexp", C), 1.0)
    s.add(r, col("fqexp", C), -1.0)
    s.add(r, col("p", C, np.zeros(nc, int)), 5.0)
    s.add(r, col("phi"), -5.0)
    # E_ffac_i (f): sum_i FACTOR*(xfac_i - xfac) = 0
    r = s.eq("E_ffac_i", nf)
    s.add(r, col("xfac_i", F), factor.sum(axis=1))
    s.add(r[ff], col("xfac", ff, fi), -factor)
    # E_xdem (c,s): ID01[SALES]*xdem = sum_l USE*x + USE(c,s,exp)*xexp
    r = s.eq("E_xdem", nc * 2).reshape(nc, 2)
    cs_c, cs_s = np.meshgrid(C, Ssrc, indexing="ij")
    s.add(r, col("xdem", cs_c, cs_s), _id01(sales))
    s.add(r[c3, s3], col("x", c3, s3, u3), -use_l)
    s.add(r, col("xexp", cs_c), -use_exp)
    # E_z (i): z = xdem(i,dom)
    r = s.eq("E_z", ni)
    s.add(r, col("z", C), 1.0)
    s.add(r, col("xdem", C, np.zeros(ni, int)), -1.0)
    # E_pB (i): p(i,imp) = pfimp + phi
    r = s.eq("E_pB", ni)
    s.add(r, col("p", C, np.ones(ni, int)), 1.0)
    s.add(r, col("pfimp", C), -1.0)
    s.add(r, col("phi"), -1.0)
    # E_pfac (f,i): pfac = ptot("hou") + ffac + ffac_i
    r = s.eq("E_pfac", nf * ni).reshape(nf, ni)
    hou = list(lay.data.locfin).index("Hou")
    s.add(r, col("pfac", ff, fi), 1.0)
    s.add(r, col("ptot", np.full_like(ff, hou)), -1.0)
    s.add(r, col("ffac", ff, fi), -1.0)
    s.add(r, col("ffac_i", ff), -1.0)
    # E_wgdpinc: VGDP*wgdpinc = sum FACTOR*(pfac + xfac)
    r = s.eq("E_wgdpinc", 1)
    s.add(r, col("wgdpinc"), vgdp)
    s.add(np.full_like(ff, r[0]), col("pfac", ff, fi), -factor)
    s.add(np.full_like(ff, r[0]), col("xfac", ff, fi), -factor)
    # E_xgdp: VGDP*xgdp = sum FACTOR*(xfac - afac)
    r = s.eq("E_xgdp", 1)
    s.add(r, col("xgdp"), vgdp)
    s.add(np.full_like(ff, r[0]), col("xfac", ff, fi), -factor)
    s.add(np.full_like(ff, r[0]), col("afac", ff, fi), factor)
    # E_wgdpexp: VGDP*wgdpexp = sum_c [sum_l USE_S*wtot + E*(p+xexp) - M*(p+xdem)]
    r = s.eq("E_wgdpexp", 1)
    r0c = np.full(nc, r[0])
    s.add(r, col("wgdpexp"), vgdp)
    s.add(np.full(nl, r[0]), col("wtot", L), -use_s[:, ni:nu].sum(axis=0))
    s.add(r0c, col("p", C, np.zeros(nc, int)), -use_exp[:, 0])
    s.add(r0c, col("xexp", C), -use_exp[:, 0])
    s.add(r0c, col("p", C, np.ones(nc, int)), sales[:, 1])
    s.add(r0c, col("xdem", C, np.ones(nc, int)), sales[:, 1])
    # E_delB: 100*VGDP*delB = sum E*(p+xexp-wgdpinc) - sum M*(p+xdem-wgdpinc)
    r = s.eq("E_delB", 1)
    r0c = np.full(nc, r[0])
    s.add(r, col("delb"), 100.0 * vgdp)
    s.add(r0c, col("p", C, np.zeros(nc, int)), -use_exp[:, 0])
    s.add(r0c, col("xexp", C), -use_exp[:, 0])
    s.add(r, col("wgdpinc"), use_exp[:, 0].sum() - sales[:, 1].sum())
    s.add(r0c, col("p", C, np.ones(nc, int)), sales[:, 1])
    s.add(r0c, col("xdem", C, np.ones(nc, int)), sales[:, 1])
    return s


def _split(lay: Layout, exogenous: frozenset) -> tuple[np.ndarray, np.ndarray]:
    exo = np.zeros(lay.n, bool)
    for var, index in exogenous:
        exo[lay.cell(var, index)] = True
    return np.flatnonzero(~exo), np.flatnonzero(exo)


class Path:
    """The run as an ODE in the shock parameter t in [0, 1]. The state is the
    log of every variable's level (``delB``: its cumulative change); the data
    follow from it by the TABLO's Update statements (``USE = p*x``,
    ``USE(c,dom,exp) = p*xexp``, ``FACTOR = pfac*xfac``, products of levels)."""

    def __init__(
        self, dataset: str, experiment: str, start: tuple | None = None
    ) -> None:
        """``start``: ``(use, factor)`` to start from instead of the HAR's."""
        data = load_simple(dataset)
        if start is not None:
            data = replace(data, use=start[0], factor=start[1])
        self.data = data
        self.lay = lay = Layout(data)
        run = read_cmf(run_cmf(dataset, experiment), data)
        self.endo, self.exo = _split(lay, run.exogenous)
        self.change = np.zeros(lay.n, bool)
        self.change[lay.offset["delb"]] = True
        shock = np.zeros(lay.n)
        for var, cells in run.shocks.items():
            for index, pct in cells.items():
                shock[lay.cell(var, index)] = pct
        # d(ln level)/dt of a percent shock; d(change)/dt of a change shock
        self.rate = np.where(self.change, shock, np.log1p(shock / 100.0))

    def coefficients(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lay, d, nu = self.lay, self.data, self.lay.nu

        def g(name: str) -> np.ndarray:
            n = int(np.prod(lay.shapes[name]))
            return y[lay.offset[name] : lay.offset[name] + n].reshape(lay.shapes[name])

        use = d.use.copy()
        use[:, :, :nu] *= np.exp(g("p")[:, :, None] + g("x"))
        use[:, 0, nu] *= np.exp(g("p")[:, 0] + g("xexp"))
        factor = d.factor * np.exp(g("pfac") + g("xfac"))
        return use, factor

    def f(self, y: np.ndarray) -> np.ndarray:
        """dy/dt: the linear system at the data of ``y``, the shock's rate on
        the exogenous cells (percent = 100 * d ln)."""
        use, factor = self.coefficients(y)
        a = build(self.lay, use, factor, self.data.sigma).matrix().tocsc()
        v = np.zeros(self.lay.n)
        v[self.exo] = np.where(self.change[self.exo], 1.0, 100.0) * self.rate[self.exo]
        rhs = -(a[:, self.exo] @ v[self.exo])
        v[self.endo] = splu(a[:, self.endo]).solve(rhs)
        return np.where(self.change, v, v / 100.0)

    def residual(self, y0: np.ndarray, y1: np.ndarray) -> np.ndarray:
        """The TABLO rows at the midpoint data of a step from ``y0`` to
        ``y1`` (states of some other solution), times the step's changes:
        ``A(D_mid) @ dv``, ``dv`` = 100 * d ln level (delB: d change)."""
        use, factor = self.coefficients(0.5 * (y0 + y1))
        a = build(self.lay, use, factor, self.data.sigma).matrix()
        dy = y1 - y0
        return a @ np.where(self.change, dy, 100.0 * dy)

    def results(self, y: np.ndarray) -> np.ndarray:
        """Cumulative results: percent changes (delB: change)."""
        return np.where(self.change, y, 100.0 * np.expm1(y))


def gragg(path: Path, steps: int) -> np.ndarray:
    """Gragg's modified midpoint over t in [0, 1] with ``steps`` (even) steps:
    the state at t = 1 (its error has only even powers of 1/steps)."""
    h = 1.0 / steps
    z0 = np.zeros(path.lay.n)
    z1 = z0 + h * path.f(z0)
    for _ in range(steps - 1):
        z0, z1 = z1, z0 + 2.0 * h * path.f(z1)
    return 0.5 * (z0 + z1 + h * path.f(z1))


def emulate(
    dataset: str,
    experiment: str,
    steps: tuple[int, ...] = (4, 6, 8),
    start: tuple | None = None,
) -> dict:
    """Gragg runs with ``steps`` extrapolated in 1/N^2 (Richardson): the
    TABLO's exact result to the order of the step counts."""
    path = Path(dataset, experiment, start)
    ys = [gragg(path, n) for n in steps]
    m = np.array([[(1.0 / n) ** (2 * k) for k in range(len(steps))] for n in steps])
    y = np.linalg.solve(m, np.vstack(ys))[0]
    return {"result": path.lay.unpack(path.results(y)), "state": y, "path": path}


def worst(a: dict, b: dict, skip: set[str] = frozenset(), only_nonzero_base: dict | None = None) -> tuple[float, str, int]:
    """Largest |a - b| over the cells of both (percentage points)."""
    best, where, n = 0.0, "", 0
    for name in a:
        if name in skip or name not in b:
            continue
        for index, v in a[name].items():
            if index not in b[name]:
                continue
            if only_nonzero_base is not None and (name, index) not in only_nonzero_base:
                continue
            n += 1
            gap = abs(v - b[name][index])
            if gap > best or not where:
                best, where = gap, f"{name}({','.join(index)})"
    return best, where, n


def check_data(model: object, data: SimpleData) -> tuple[np.ndarray, np.ndarray]:
    """USE and FACTOR at our solved ``check`` period: P*X, P*XEXP, PT*XT."""
    from equilibria.templates.horridge_simple.calibration import leaf

    v = model.value  # type: ignore[attr-defined]
    nu = len(data.locusr)
    use = np.zeros_like(data.use)
    for a, c in enumerate(data.coms):
        for b, s in enumerate(("dom", "imp")):
            p = v("P", (leaf(c, s),), "check")
            for k, u in enumerate(data.locusr):
                use[a, b, k] = p * v("X", (leaf(c, s), u), "check")
        use[a, 0, nu] = v("P", (leaf(c, "dom"),), "check") * v("XEXP", (c,), "check")
    factor = np.array(
        [[v("PT", (f, i), "check") * v("XT", (f, i), "check") for i in data.inds]
         for f in data.facs]
    )  # fmt: skip
    return use, factor


def our_path_residuals(ex: object, dataset: str, experiment: str, points: int) -> dict:
    """Our solution put into the TABLO: ``points`` levels solves along the
    shock (``steps.solve_along``, the template's own path), each step's
    changes into the TABLO rows at the step's midpoint data (``Path.residual``,
    started from our check data), summed over the steps. Per row: the sum
    over the sum of |terms| (relative; the scale floored at 1e-8 of the
    largest row's, so a row that does not move is not all round-off). Rows that read a zero-base cell (no
    level to take a log of) and E_xgdp (its level is the step's own sum) are
    left out and counted."""
    from equilibria.core.recipe import StepContext
    from equilibria.templates.horridge_simple.parity import VARIABLES, levels_index
    from equilibria.templates.horridge_simple.steps import solve_along

    m = ex.model  # type: ignore[attr-defined]
    data = load_simple(dataset)
    path = Path(dataset, experiment, check_data(m, data))
    lay = path.lay
    cells = []  # (emulator column, levels var, levels key, kind)
    for name, (var, tpl, kind) in VARIABLES.items():
        for index in lay.unpack(np.zeros(lay.n))[name]:
            cells.append((lay.cell(name, index), var, levels_index(tpl, index), kind))
    zero = np.zeros(lay.n, bool)
    zero[lay.offset["xgdp"]] = True
    for col, var, key, kind in cells:
        if kind != "change" and m.value(var, key, "base") == 0.0:
            zero[col] = True

    def state(p: str) -> np.ndarray:
        y = np.zeros(lay.n)
        for col, var, key, kind in cells:
            if zero[col]:
                continue
            c, v = m.value(var, key, "check"), m.value(var, key, p)
            y[col] = v - c if kind == "change" else np.log(v / c)
        return y

    recipe = ex.recipe  # type: ignore[attr-defined]
    period = recipe.periods[-1]
    ctx = StepContext(model=m, template=None, recipe=recipe, period=period,
                      prior=recipe.prior(period))  # fmt: skip
    ys = [state("shock")]
    codes = solve_along(ctx, points, lambda _t: ys.append(state("shock")))
    ys.append(np.zeros(lay.n))
    ys.reverse()
    a0 = build(lay, *path.coefficients(ys[0]), data.sigma).matrix()
    skip = np.asarray(abs(a0[:, zero]).sum(axis=1)).ravel() > 0
    total = np.zeros(a0.shape[0])
    scale = np.zeros(a0.shape[0])
    for y0, y1 in zip(ys[:-1], ys[1:], strict=True):
        use, factor = path.coefficients(0.5 * (y0 + y1))
        a = build(lay, use, factor, data.sigma).matrix()
        dv = np.where(path.change, y1 - y0, 100.0 * (y1 - y0))
        total += a @ dv
        scale += abs(a) @ abs(dv)
    # a row whose terms barely move is all round-off: floor its scale at 1e-8
    # of the largest row's (its relative residual is then that of the system)
    rel = np.where(skip, 0.0, abs(total) / np.maximum(scale, 1e-8 * scale.max()))
    absr = np.where(skip, 0.0, abs(total))
    r = int(np.argmax(rel))
    sysm = build(lay, *path.coefficients(ys[0]), data.sigma)
    return {
        "points": points,
        "path_codes_ok": all(c == "optimal" for c in codes),
        "rows": int((~skip).sum()),
        "rows_left_out": int(skip.sum()),
        "max_rel": float(rel.max()),
        "max_rel_row": f"{sysm.equation_of(r)} (row {r})",
        "max_rel_row_sum_and_scale": (float(total[r]), float(scale[r])),
        "max_abs": float(absr.max()),
        "max_abs_row": sysm.equation_of(int(np.argmax(absr))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", help="dataset/experiment")
    ap.add_argument("--steps", default="4,6,8")
    ap.add_argument("--also", default="", help="a second step triple, to show convergence")
    ap.add_argument("--path", default="", help="K[,K2]: our path's residuals in the TABLO")
    a = ap.parse_args()
    dataset, experiment = a.run.split("/")
    from equilibria.templates.horridge_simple.parity import (
        VARIABLES,
        levels_index,
        reference_changes,
    )
    from equilibria.templates.horridge_simple.template import run_exercise

    steps = tuple(int(x) for x in a.steps.split(","))
    gemsim = reference_changes(dataset, experiment)
    ex = run_exercise(dataset, experiment)
    m = ex.model
    t0 = time.perf_counter()
    emu = emulate(dataset, experiment, steps)["result"]
    t_emu = time.perf_counter() - t0
    start = check_data(m, load_simple(dataset))
    emu_check = emulate(dataset, experiment, steps, start)["result"]
    ours: dict[str, dict[tuple, float]] = {}
    nonzero: set = set()
    for name, cells in gemsim.items():
        if name not in VARIABLES:
            continue
        var, tpl, kind = VARIABLES[name]
        ours[name] = {}
        for index in cells:
            key = levels_index(tpl, index)
            c, s = m.value(var, key, "check"), m.value(var, key, "shock")
            if kind == "change":
                ours[name][index] = s - c
                nonzero.add((name, index))
            elif m.value(var, key, "base") != 0.0:
                ours[name][index] = 100.0 * (s / c - 1.0)
                nonzero.add((name, index))
    out = {
        "run": a.run,
        "steps": steps,
        "emulator_seconds": round(t_emu, 1),
        "gemsim_vs_emulator": worst(gemsim, emu, only_nonzero_base=nonzero),
        "ours_vs_emulator": worst(ours, emu, only_nonzero_base=nonzero),
        "ours_vs_emulator_from_check": worst(ours, emu_check, only_nonzero_base=nonzero),
        "gemsim_vs_emulator_from_check": worst(gemsim, emu_check, only_nonzero_base=nonzero),
        "emulator_har_vs_check_start": worst(emu, emu_check, only_nonzero_base=nonzero),
        "ours_vs_gemsim": worst(ours, gemsim, only_nonzero_base=nonzero),
        "xgdp": {
            "emulator": emu["xgdp"][()],
            "emulator_from_check": emu_check["xgdp"][()],
            "gemsim": gemsim["xgdp"][()],
        },
    }
    if a.also:
        steps2 = tuple(int(x) for x in a.also.split(","))
        emu2 = emulate(dataset, experiment, steps2)["result"]
        out["emulator_vs_emulator"] = (steps2, worst(emu, emu2))
    for k in (int(x) for x in a.path.split(",") if x):
        out[f"our_path_K{k}"] = our_path_residuals(ex, dataset, experiment, k)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

"""Leave out the tiny activities of a GTAP v7 base, with its accounts balanced again.

An activity of a few thousand dollars says nothing about its economy, but it can stop
the solver: GTAP 10A 40x41 with tariffs +10 % does not solve with six activities under
100,000 dollars and solves in one go without them (MAR-370). ``drop_tiny`` works on the
flows as they are in the file, in millions of dollars, before the base is read:

1. an activity that sells less than ``limit`` goes, with all it buys; then what is left
   without a supplier or without a buyer goes, until nothing changes;
2. the other flows move as little as possible for their size, the least ``sum((x - x0)**2
   / x0)`` for which every account of ``check_basedata`` holds. Tax rates do not move: a
   flow at purchasers' prices follows its value at basic prices.

Step 2 is one sparse linear system, solved in a second or two on the 20x76.
"""

from __future__ import annotations

import dataclasses
import logging
import warnings
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from equilibria.babel.har.symbols import HeaderArray
    from equilibria.templates.gtap.gtap_sets import GTAPSets

_log = logging.getLogger(__name__)

_FINAL = tuple(f"V{s}{u}B" for s in "DM" for u in "PGI")
#: What moves. Every other flow follows one of these; VDEP and VKB stay as they are.
_FREE = ("VDFB", "VMFB", "EVFB", "MAKB", *_FINAL, "VXSB", "VTWR", "VST", "SAVE")
#: SAVE may be zero or negative, so its size is at least this share of the private
#: spending on domestic goods.
_SAVE_SIZE = 1e-3
#: One account follows from the others (Walras' law): the least that makes the scaled
#: system regular.
_REGULAR = 1e-12
#: Each pass takes the gap left by rounding down; the third changes nothing.
_PASSES = 6

Flows = dict[str, np.ndarray]


def drop_tiny(
    headers: Mapping[str, HeaderArray], sets: GTAPSets, limit: float
) -> dict[str, HeaderArray]:
    """``headers`` (a base that passed ``check_basedata``) without the activities that
    sell less than ``limit`` million dollars. Says what it dropped in a warning; with
    nothing to drop, the headers come back as they are. The input is not changed."""
    if not limit > 0:
        raise ValueError(f"the limit is in million dollars and above 0, got {limit!r}")
    old = {k.upper(): np.array(h.array, dtype=float) for k, h in headers.items()
           if np.asarray(h.array).dtype.kind == "f"}  # fmt: skip
    sales = old["MAKB"].sum(0)
    gone = np.argwhere((sales > 0) & (sales < limit))
    if not len(gone):
        _log.info("no activity sells less than %g million dollars", limit)
        return dict(headers)
    new = {k: v.copy() for k, v in old.items()}
    _drop(new, gone)
    moved = _balance(new, old, [list(sets.i).index(m) for m in sets.marg])
    _follow(new, old)
    acts, regs = list(sets.a), list(sets.r)
    listed = [f"{acts[a]} in {regs[r]} ({sales[a, r] * 1e6:,.0f} dollars)"
              for a, r in gone]  # fmt: skip
    _log.info("dropped activities: %s", "; ".join(listed))
    more = f" and {len(listed) - 10} more" if len(listed) > 10 else ""
    warnings.warn(
        f"{len(listed)} activities that sell less than {limit:g} million dollars are "
        f"out of the base: {'; '.join(listed[:10])}{more}. The other flows moved to keep "
        f"the accounts balanced, those over 1 million dollars by {moved:.2%} at most",
        stacklevel=2,
    )
    return {
        k: dataclasses.replace(
            h, array=new[k.upper()].astype(np.asarray(h.array).dtype)
        )
        if k.upper() in new
        else h
        for k, h in headers.items()
    }


def _drop(g: Flows, gone: np.ndarray) -> None:
    """Zero the activities ``gone``, then what has no supplier or no buyer left."""
    for a, r in gone:
        for k in ("MAKB", "VDFB", "VMFB", "EVFB"):
            g[k][:, a, r] = 0.0
    while True:
        before = sum(np.count_nonzero(g[k]) for k in _FREE)
        unmade = g["MAKB"].sum(1) <= 0
        g["VDFB"][np.broadcast_to(unmade[:, None, :], g["VDFB"].shape)] = 0.0
        g["VXSB"][np.broadcast_to(unmade[:, :, None], g["VXSB"].shape)] = 0.0
        for k in ("VDPB", "VDGB", "VDIB"):
            g[k][unmade] = 0.0
        not_imported = g["VXSB"].sum(1) <= 0
        g["VMFB"][np.broadcast_to(not_imported[:, None, :], g["VMFB"].shape)] = 0.0
        for k in ("VMPB", "VMGB", "VMIB"):
            g[k][not_imported] = 0.0
        unused = g["VMFB"].sum(1) + g["VMPB"] + g["VMGB"] + g["VMIB"] <= 0
        g["VXSB"][np.broadcast_to(unused[:, None, :], g["VXSB"].shape)] = 0.0
        g["VTWR"][:, g["VXSB"] == 0] = 0.0
        if sum(np.count_nonzero(g[k]) for k in _FREE) == before:
            return


def _rate(g: Flows, top: str, bottom: str) -> np.ndarray:
    ones = np.ones_like(g[top])
    return np.divide(g[top], g[bottom], out=ones, where=g[bottom] != 0)


def _balance(g: Flows, old: Flows, margins: list[int]) -> float:
    """Move the free flows of ``g`` so that every account holds, and write the flows at
    the other prices with the tax rates of ``old``. ``margins``: the place of each margin
    among the commodities. Returns the largest relative move of a flow over 1 million."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    at_p = {k: _rate(old, k[:3] + "P", k) for k in ("VDFB", "VMFB", "EVFB", *_FINAL)}
    sold, fob = _rate(old, "MAKS", "MAKB"), _rate(old, "VFOB", "VXSB")
    tariff = _rate(old, "VMSB", "VCIF")

    cells, n = {}, 0
    for k in _FREE:
        keep = np.ones(g[k].shape, bool) if k == "SAVE" else g[k] != 0
        cells[k] = np.full(g[k].shape, -1)
        cells[k][keep] = np.arange(n, n + keep.sum())
        n += int(keep.sum())
    x0 = np.concatenate([g[k][cells[k] >= 0] for k in _FREE])
    entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def put(row: np.ndarray, k: str, coef: Any) -> None:
        on = cells[k] >= 0
        shape = g[k].shape
        entries.append((np.broadcast_to(row, shape)[on], cells[k][on],
                        np.broadcast_to(coef, shape)[on]))  # fmt: skip

    n_rows = _accounts(put, at_p, sold, fob, tariff, margins)
    rows, cols, coefs = (np.concatenate(part) for part in zip(*entries, strict=True))
    K = sp.csr_matrix((coefs, (rows, cols)), (n_rows, n))
    want = np.zeros(n_rows)
    want[-len(g["VDEP"]) :] = g["VDEP"]
    live = np.asarray(abs(K).sum(1)).ravel() > 0
    K, want = K[live], want[live]

    size = np.abs(x0)
    save = cells["SAVE"]
    size[save] = np.maximum(size[save], _SAVE_SIZE * g["VDPB"].sum(0))
    D = sp.diags(1 / np.sqrt(np.asarray(abs(K).power(2) @ size).ravel()))
    N = (D @ K @ sp.diags(size) @ K.T @ D).tocsc()
    lu = sla.splu(N + _REGULAR * sp.identity(N.shape[0], format="csc"))
    x = x0.copy()
    for _ in range(_PASSES):
        x += size * (K.T @ (D @ lu.solve(D @ (want - K @ x))))
    turned = (x <= 0) & (x0 > 0)
    if turned.any():
        raise ValueError(
            f"the base cannot be balanced without the activities under the limit: "
            f"{int(turned.sum())} flows would change sign. Use a lower limit"
        )

    for k in _FREE:
        g[k][cells[k] >= 0] = x[cells[k][cells[k] >= 0]]
    for k, rate in at_p.items():
        g[k[:3] + "P"] = g[k] * rate
    g["MAKS"] = g["MAKB"] * sold
    g["VFOB"] = g["VXSB"] * fob
    g["VCIF"] = g["VFOB"] + g["VTWR"].sum(0)
    g["VMSB"] = g["VCIF"] * tariff
    big = np.abs(x0) > 1.0
    return float((np.abs(x - x0)[big] / np.abs(x0)[big]).max(initial=0.0))


def _accounts(
    put: Callable[[np.ndarray, str, Any], None],
    at_p: Flows,
    sold: np.ndarray,
    fob: np.ndarray,
    tariff: np.ndarray,
    margins: list[int],
) -> int:
    """The accounts of ``check_basedata``, one row each, by ``put(row, flow, coefficient)``;
    returns how many. The last ones are the incomes of the regions, equal to VDEP; the
    others are equal to zero. The saving of the world follows from them."""
    nc, na, nr = at_p["VDFB"].shape
    c, r = np.arange(nc), np.arange(nr)
    cost = np.arange(na)[None, :, None] * nr + r[None, None, :]
    supply = na * nr
    imports = supply + nc * nr
    margin = imports + nc * nr
    income = margin + len(margins)
    use = c[:, None, None] * nr + r[None, None, :]  # (commodity, any, region)
    good = c[:, None] * nr + r[None, :]

    # costs of an activity = its sales
    for k in ("VDFB", "VMFB", "EVFB"):
        put(cost, k, at_p[k])
    put(cost, "MAKB", -sold)
    # supply of a commodity = its uses
    put(supply + use, "MAKB", 1.0)
    put(supply + use, "VDFB", -1.0)
    put(supply + c[:, None, None] * nr + r[None, :, None], "VXSB", -1.0)
    put(supply + np.array(margins, int)[:, None] * nr + r[None, :], "VST", -1.0)
    # imports of a commodity = their uses
    put(imports + use, "VXSB", fob * tariff)
    put(imports + use[None], "VTWR", tariff[None])
    put(imports + use, "VMFB", -1.0)
    for u in "PGI":
        put(supply + good, f"VD{u}B", -1.0)
        put(imports + good, f"VM{u}B", -1.0)
    # transport margins supplied = used
    m = margin + np.arange(len(margins))
    put(m[:, None], "VST", 1.0)
    put(m[:, None, None, None], "VTWR", -1.0)
    # factors + taxes - VDEP = private and government spending + SAVE
    here = income + r[None, None, :]
    put(here, "EVFB", at_p["EVFB"])
    put(here, "MAKB", 1 - sold)
    for k in ("VDFB", "VMFB"):
        put(here, k, at_p[k] - 1)
    for k in _FINAL:
        spent = at_p[k] if k[2] in "PG" else 0.0
        put(income + r[None, :], k, at_p[k] - 1 - spent)
    put(income + r[None, :, None], "VXSB", fob - 1)
    put(here, "VXSB", fob * (tariff - 1))
    put(here[None], "VTWR", (tariff - 1)[None])
    put(income + r, "SAVE", -1.0)
    return income + nr


def _follow(g: Flows, old: Flows) -> None:
    """The flows the accounts do not name move with the one they are part of."""
    for k in ("EVOS", "FBEP", "FTRV"):
        if k in g:
            part = np.zeros_like(old[k])
            np.divide(g["EVFB"], old["EVFB"], out=part, where=old["EVFB"] != 0)
            g[k] = old[k] * part
    if "VOSB" in g:
        made, before = g["MAKB"].sum(1), old["MAKB"].sum(1)
        part = np.divide(made, before, out=np.zeros_like(made), where=before != 0)
        g["VOSB"] = old["VOSB"] * part

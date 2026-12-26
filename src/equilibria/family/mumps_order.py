"""The pivot order of a large GTAP system: region by region, what joins them last.

MUMPS's default order (AMD) looks for few nonzeros and knows nothing of the model. On a
40x50 it takes a minute to find, and its factorization piles up one dense block per
region, 7 GB in all. The model says where to cut: a region's cells reach the other
regions only through the traded goods (a price and a quantity per good and exporter) and
a few world totals. So the order is

1. the cells inside one region or one bilateral flow, by minimum degree;
2. each region's composite imports (the cells the bilateral flows feed), region by region;
3. the traded goods and world totals.

The regions of step 2 are chained with explicit zeros: MUMPS then folds each region's
block into the next one instead of keeping them all until the end. The solution does not
depend on the order; time and memory do.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from equilibria.family.labels import PeriodKeys, RowKeys

# below this many unknowns MUMPS is not the peak: its default order stays
MIN_UNKNOWNS = 100_000
# the cells that join the regions are few; an order with more than 1 cell in MAX_JOINT
# there is not worth it (a model without this structure)
MAX_JOINT = 50

# ``analyse(matrix, icntl6, icntl7)``: MUMPS's (UNS_PERM, SYM_PERM), from 1
Analyse = Callable[[Any, int, int], "tuple[np.ndarray, np.ndarray]"]
_MATCH, _NO_MATCH = 7, 0  # ICNTL(6)
_AMD, _QAMD = 0, 6  # ICNTL(7); QAMD is the quickest when only the matching is wanted


def cell_regions(
    comps: Any, offsets: dict[str, int], n: int, regions: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """For every global id of ``CellIndex`` (rows or columns): its last region (-1: none;
    the importer of a flow) and whether its component runs over two regions."""
    code = {r: i for i, r in enumerate(regions)}
    last = np.full(n, -1, dtype=np.int32)
    two = np.zeros(n, dtype=bool)
    for name, comp in comps.items():
        o, keys = offsets[name], comp.keys
        m = len(keys)
        if not m:
            continue
        found = _region_columns(keys, code)
        if found:
            last[o : o + m] = found[-1]
            two[o : o + m] = len(found) > 1
    return last, two


def _region_columns(keys: Any, code: dict[str, int]) -> list[np.ndarray]:
    """Region of every key at each position whose labels are all regions."""
    out = []
    if isinstance(keys, PeriodKeys):
        for j, axis in enumerate(keys.axes[:-1]):
            if all(a in code for a in axis):
                of_axis = np.array([code[a] for a in axis], dtype=np.int32)
                out.append(of_axis[keys.codes(j)[0]])
        return out
    bodies = keys.bodies if isinstance(keys, RowKeys) else [k[:-1] for k in keys]
    if len({len(b) for b in bodies}) != 1:
        return out
    for j in range(len(bodies[0])):
        if all(b[j] in code for b in bodies):
            col = np.fromiter(
                (code[b[j]] for b in bodies), dtype=np.int32, count=len(bodies)
            )
            out.append(np.tile(col, len(keys) // len(bodies)))
    return out


class MumpsOrder:
    """The order for one squared system. ``fit(J, analyse)`` finds it for the Jacobian
    ``J``; then ``colperm`` is the column paired with each row, ``perm`` the place of each
    in the pivot sequence (from 1) and ``link`` adds the chain to ``J[:, colperm]``.

    ``row`` / ``col``: ``(region, two)`` of each squared row / column
    (:func:`cell_regions`). ``store``: a dict of the run; a Jacobian of the same pattern
    takes the order found before."""

    def __init__(self, row: Any, col: Any, store: dict | None = None) -> None:
        self._row, self._col = row, col
        self._store = {} if store is None else store
        self.colperm: np.ndarray | None = None
        self.perm: np.ndarray | None = None
        self._chain = (np.zeros(0, np.int32), np.zeros(0, np.int32))
        self.joint = 0

    def fit(self, J: Any, analyse: Analyse) -> bool:
        """``False`` when the system has no such structure (or a row no pivot)."""
        J = J.tocsr()
        sig = (
            J.shape,
            J.nnz,
            hashlib.sha256(J.indptr.tobytes() + J.indices.tobytes()).hexdigest(),
        )
        hit = self._store.get("order")
        if hit is not None and hit[0] == sig:
            _, colperm, perm, chain, joint = hit
            if _pivots_present(J, colperm):
                self.colperm, self.perm = colperm, perm
                self._chain, self.joint = chain, joint
                return True
        uns, _ = analyse(J, _MATCH, _QAMD)
        colperm = np.asarray(uns, dtype=np.int64) - 1
        if not _pivots_present(J, colperm):
            return False
        found = self._by_region(J[:, colperm].tocsr(), colperm, analyse)
        if found is None:
            return False
        self.colperm = colperm
        self.perm, self._chain, self.joint = found
        self._store["order"] = (sig, colperm, *found)
        return True

    def _by_region(self, JP: Any, colperm: np.ndarray, analyse: Analyse) -> Any:
        n = JP.shape[0]
        (r_reg, r_two), (c_reg, c_two) = self._row, self._col
        reg = np.where(c_reg[colperm] >= 0, c_reg[colperm], r_reg)
        joint = _joint(JP, reg)
        if joint.sum() * MAX_JOINT > n or joint.all():
            return None
        flow = (r_two | c_two[colperm]) & ~joint
        middle = _touches(JP, flow) & ~flow & ~joint
        inside = np.flatnonzero(~joint & ~middle)
        _, place = analyse(JP[inside][:, inside], _NO_MATCH, _AMD)
        mid = np.flatnonzero(middle)
        mid = mid[np.argsort(reg[mid], kind="stable")]
        order = np.concatenate([inside[np.argsort(place)], mid, np.flatnonzero(joint)])
        perm = np.empty(n, dtype=np.int32)
        perm[order] = np.arange(1, n + 1, dtype=np.int32)
        # the last import cell of a region to the first of the next one
        cut = np.flatnonzero(np.diff(reg[mid])) + 1
        chain = (mid[cut - 1].astype(np.int32), mid[cut].astype(np.int32))
        return perm, chain, int(joint.sum())

    def link(self, JP: Any) -> Any:
        """``JP`` with the chain's entries stored (zeros)."""
        coo = JP.tocoo()
        r, c = self._chain
        return sp.csr_matrix(
            (
                np.concatenate([coo.data, np.zeros(len(r))]),
                (np.concatenate([coo.row, r]), np.concatenate([coo.col, c])),
            ),
            shape=JP.shape,
        )


def _pivots_present(J: Any, colperm: np.ndarray) -> bool:
    n = J.shape[0]
    if len(np.unique(colperm)) != n:
        return False
    return int(np.count_nonzero(J[:, colperm].diagonal())) == n


def _joint(JP: Any, reg: np.ndarray) -> np.ndarray:
    """The pivots that join the regions: those of no region, and a cover of the entries
    between pivots of two regions, the ones with most such entries first."""
    n = JP.shape[0]
    coo = JP.tocoo()
    out = reg < 0
    a, b = coo.row, coo.col
    e = (reg[a] != reg[b]) & ~out[a] & ~out[b]
    a, b = a[e], b[e]
    while len(a):
        deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
        top = int(np.max(deg))
        if top > 2:
            out[deg > top // 2] = True
        else:
            out[np.where(deg[a] >= deg[b], a, b)] = True
        e = ~out[a] & ~out[b]
        a, b = a[e], b[e]
    return out


def _touches(JP: Any, mask: np.ndarray) -> np.ndarray:
    """Pivots with an entry in the row or the column of one of ``mask``."""
    coo = JP.tocoo()
    out = np.zeros(len(mask), dtype=bool)
    out[coo.row[mask[coo.col]]] = True
    out[coo.col[mask[coo.row]]] = True
    return out


def order_for(run: Any, sq: Any, mp: Any) -> MumpsOrder | None:
    """The order for the squared system ``sq`` of ``run``; ``None`` for a small one or
    one without the integer ids ``square`` gives."""
    ids = sq.ids
    if ids is None or len(sq.col_names) < MIN_UNKNOWNS:
        return None
    if (ids.row_gid < 0).any() or (ids.col_gid < 0).any():
        return None
    index, store = ids.index, run.mumps_order
    if store.get("index") is not index:
        store.clear()
        store["index"] = index
        store["regions"] = tuple(
            cell_regions(comps, off, len(names), run.regions)
            for comps, off, names in (
                (mp.rows, index.row_off, index.row_names),
                (mp.vars, index.var_off, index.col_names),
            )
        )
    (r_reg, r_two), (c_reg, c_two) = store["regions"]
    return MumpsOrder(
        (r_reg[ids.row_gid], r_two[ids.row_gid]),
        (c_reg[ids.col_gid], c_two[ids.col_gid]),
        store,
    )


__all__ = ["MIN_UNKNOWNS", "MumpsOrder", "cell_regions", "order_for"]

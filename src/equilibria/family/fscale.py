"""Per-row convergence scale of the Newton-TR relative residual, from the family records.

Pyomo's path scales row ``i`` by ``max(1, |x_j|)`` over the *unfixed* variables
``identify_variables(c.body, include_fixed=False)`` finds in it, structural zeros
included (``path_capi``, ``TR_RELTOL``). The family route reads the same set off the
recorded rows: the variable leaves of ``lhs`` and ``rhs`` as the rule wrote them, **before**
the zero folding ``compile_family`` does (a leaf multiplied by a fixed 0 is gone from the
compiled terms and the J pattern, but Pyomo still lists it). A leaf counts when its cell
is free; a NaN level is skipped, as Pyomo skips a variable without value.

``pyomo_fscale_from_photo`` recomputes Pyomo's number from a reference capture (photo B's
incidence, fixed flags and levels) so the two can be compared bitwise.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from equilibria.family.packed import PackedRecords
from equilibria.family.recorder import Node


def row_leaves(res: Any) -> set[tuple[str, int]]:
    """Variable leaves ``(var, flat index)`` of a recorded residual, both sides."""
    out: set[tuple[str, int]] = set()
    for side in (res.lhs, res.rhs):
        if isinstance(side, Node):
            out.update(side.var_leaves())
    return out


class RowLeaves:
    """``row_leaves`` of every record of a recording (family order, record order) as
    arrays: row ``k`` reads the cells ``(vars[code[i]], flat[i])`` for ``i`` in
    ``indptr[k]:indptr[k + 1]``, each once, sorted. ``fam_off[family]`` is the row of
    the family's first record. Walking the trees once per recording, it is saved with
    the records (``FamilyBackend.row_leaves``)."""

    def __init__(self, records: Mapping[str, Sequence]) -> None:
        if all(isinstance(r, PackedRecords) for r in records.values()):
            self._from_packed(records)
            return
        self.vars: list[str] = []
        code_of: dict[str, int] = {}
        self.fam_off: dict[str, int] = {}
        counts: list[int] = []
        codes: list[int] = []
        flats: list[int] = []
        for fam, recs in records.items():
            self.fam_off[fam] = len(counts)
            for _, res in recs:
                leaves = sorted(
                    (code_of.setdefault(v, len(code_of)), flat)
                    for v, flat in row_leaves(res)
                )
                counts.append(len(leaves))
                for c, f in leaves:
                    codes.append(c)
                    flats.append(f)
        self.vars = list(code_of)
        self.n_rows = len(counts)
        self.indptr = np.zeros(self.n_rows + 1, dtype=np.int64)
        np.cumsum(np.asarray(counts, dtype=np.int64), out=self.indptr[1:])
        self.code = np.asarray(codes, dtype=np.int64)
        self.flat = np.asarray(flats, dtype=np.int64)

    def _from_packed(self, records: Mapping[str, Any]) -> None:
        """The same arrays, read off the packed rows without building their trees."""
        code_of: dict[str, int] = {}
        self.fam_off = {}
        counts, codes, flats = [], [], []
        n = 0
        for fam, recs in records.items():
            self.fam_off[fam] = n
            n += len(recs)
            ren = np.array(
                [code_of.setdefault(v, len(code_of)) for v in recs.vars],
                dtype=np.int64,
            )
            row = np.repeat(np.arange(len(recs), dtype=np.int64), np.diff(recs.nv))
            code = ren[recs.code] if len(ren) else np.zeros(0, dtype=np.int64)
            flat = recs.flat.astype(np.int64)
            o = np.lexsort((flat, code, row))
            row, code, flat = row[o], code[o], flat[o]
            new = np.ones(len(row), dtype=bool)
            new[1:] = (
                (row[1:] != row[:-1])
                | (code[1:] != code[:-1])
                | (flat[1:] != flat[:-1])
            )
            counts.append(np.bincount(row[new], minlength=len(recs)))
            codes.append(code[new])
            flats.append(flat[new])
        none = [np.zeros(0, dtype=np.int64)]
        self.vars = list(code_of)
        self.n_rows = n
        self.indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.concatenate(counts or none), out=self.indptr[1:])
        self.code = np.concatenate(codes or none)
        self.flat = np.concatenate(flats or none)

    def leaves(self, k: int) -> set[tuple[str, int]]:
        """``row_leaves`` of row ``k``."""
        lo, hi = int(self.indptr[k]), int(self.indptr[k + 1])
        return {
            (self.vars[c], f)
            for c, f in zip(
                self.code[lo:hi].tolist(), self.flat[lo:hi].tolist(), strict=True
            )
        }


def row_name(family: str, idx: tuple) -> str:
    lab = ",".join(str(i) for i in idx)
    return f"{family}[{lab}]" if lab != "" else family


def record_fscale(
    records: Mapping[str, Sequence],
    values: Mapping[str, np.ndarray],
    free: Mapping[str, np.ndarray],
    keep: Callable[[str], bool] | None = None,
) -> dict[str, float]:
    """``{row name: fscale}`` for the recorded rows.

    ``values[v]`` / ``free[v]`` are the dense level and free-cell arrays of variable
    ``v`` (``var_domains`` order, flat C-order index = the leaf's second element).
    ``keep(name)`` restricts the rows computed (skips the work for rows not wanted).
    """
    flat_v = {v: np.asarray(a).ravel() for v, a in values.items()}
    flat_f = {v: np.asarray(a).ravel() for v, a in free.items()}
    out: dict[str, float] = {}
    for fam, recs in records.items():
        for idx, res in recs:
            name = row_name(fam, idx)
            if keep is not None and not keep(name):
                continue
            mag = 1.0
            for v, flat in row_leaves(res):
                if flat_f[v][flat]:
                    x = abs(float(flat_v[v][flat]))
                    if x == x:  # NaN: Pyomo has no value for it
                        mag = max(mag, x)
            out[name] = mag
    return out


class LeafTable:
    """The variable leaves of every recorded row of a recording (family order, record
    order: the rows of its system), as flat positions into the concatenation of the
    variables' dense arrays in ``var_order``. Built once per recording; :meth:`fscale`
    is then ``record_fscale`` of every row as array operations."""

    def __init__(
        self, records: Mapping[str, Sequence] | RowLeaves, sizes: Mapping[str, int]
    ) -> None:
        self.var_order = list(sizes)
        self.sizes = dict(sizes)
        off, o = {}, 0
        for v in self.var_order:
            off[v] = o
            o += int(sizes[v])
        leaves = records if isinstance(records, RowLeaves) else RowLeaves(records)
        var_off = np.array([off[v] for v in leaves.vars], dtype=np.int64)
        self.n_rows = leaves.n_rows
        self.pos = var_off[leaves.code] + leaves.flat
        self.owner = np.repeat(
            np.arange(self.n_rows, dtype=np.int64), np.diff(leaves.indptr)
        )

    def fscale(
        self, values: Mapping[str, np.ndarray], free: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """Per row ``max(1, |x_j|)`` over its free, non-NaN leaves (``record_fscale``)."""
        x = np.concatenate(
            [np.asarray(values[v], dtype=float).ravel() for v in self.var_order]
        )
        f = np.concatenate(
            [np.asarray(free[v], dtype=bool).ravel() for v in self.var_order]
        )
        a = np.abs(x[self.pos])
        use = f[self.pos] & (a == a)  # NaN: Pyomo has no value for it
        out = np.ones(self.n_rows)
        np.maximum.at(out, self.owner[use], a[use])
        return out


_LEAF_TABLES: list[tuple[Any, tuple, LeafTable]] = []  # (records, sizes, table)
_LEAF_TABLES_KEPT = 4


def leaf_table(
    records: Mapping[str, Sequence],
    values: Mapping[str, np.ndarray],
    leaves: RowLeaves | None = None,
) -> LeafTable:
    """The :class:`LeafTable` of ``records`` over the variables (and their sizes) of
    ``values``, kept for the recordings used last (the recordings live for the run).
    ``leaves``: the recording's :class:`RowLeaves` when it has them (no tree walk)."""
    sizes = tuple((v, int(np.asarray(a).size)) for v, a in values.items())
    for rec, sz, table in _LEAF_TABLES:
        if rec is records and sz == sizes:
            return table
    table = LeafTable(records if leaves is None else leaves, dict(sizes))
    _LEAF_TABLES.append((records, sizes, table))
    del _LEAF_TABLES[:-_LEAF_TABLES_KEPT]
    return table


def pyomo_fscale_from_photo(b: Any, a2: Any) -> dict[str, float]:
    """Pyomo's fscale of every squared row of call photo ``b``, recomputed from it.

    ``b.incidence`` lists, per row of ``b.con_names``, the variables of its body
    (``include_fixed=True``); the free ones are read at photo B's fixed flags and
    levels. Photo B holds the active period only: a variable of another period is read
    from ``a2`` (the end of the same ``prepare``). Loop and ``max`` as in ``path_capi``.
    """
    cell: dict[str, tuple[float, bool]] = {}
    for photo in (a2, b):  # B last: it wins for the active period
        for name, vc in photo.vars.items():
            for k, v, fx in zip(vc.keys, vc.value, vc.fixed, strict=True):
                cell[f"{name}[{','.join(k)}]" if k else name] = (float(v), bool(fx))
    out: dict[str, float] = {}
    for con, names in zip(b.con_names, b.incidence, strict=True):
        mag = 1.0
        for n in names:
            v, fixed = cell[n]
            if not fixed and v == v:
                mag = max(mag, abs(v))
        out[con] = mag
    return out

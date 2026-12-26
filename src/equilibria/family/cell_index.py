"""Integer ids for the cells and rows of one run's multiperiod arrays.

``prep_square.square`` used to build the name of every active row and free column, sort
the name lists and look names up in dicts, once per solve call. The names do not change
within a run, so ``CellIndex`` builds them once and ranks them: ``row_rank`` /
``col_rank`` give the position of every row / variable cell in the global sort of the
names (Python's string order, code point by code point), so the sorted active subset of
a call is ``argsort`` of the ranks of a mask, with exactly the order ``list.sort`` of
the subset's names gives.

Ids are global: a row is ``row_off[family] + i`` and a variable cell
``var_off[name] + i`` for position ``i`` in the family's / variable's arrays.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.family.labels import Names, PeriodKeys, Positions
from equilibria.family.mp_arrays import MPArrays, _name


class CellIndex:
    def __init__(self, mp: MPArrays) -> None:
        self._keys = {n: v.keys for n, v in mp.vars.items()}
        self._row_keys = {n: r.keys for n, r in mp.rows.items()}
        self.var_off: dict[str, int] = {}
        self.row_off: dict[str, int] = {}
        self._bind_names(mp)
        for off, comps in ((self.var_off, mp.vars), (self.row_off, mp.rows)):
            o = 0
            for n, c in comps.items():
                off[n] = o
                o += len(c.keys)
        self.col_rank = self.col_names.ranks()
        self.row_rank = self.row_names.ranks()
        self._period_ids: dict[tuple[str, str, str], np.ndarray] = {}
        self._var_pos: dict[str, dict[tuple, int]] = {}
        self._name_gid: dict[str, dict[str, int]] = {}
        self.cache: dict[Any, Any] = {}  # derived per-run tables (see ArrayIncidence)
        self._store: tuple[Any, tuple] | None = None  # see bind_store

    def _bind_names(self, mp: MPArrays) -> None:
        self.col_names = Names((n, v.keys) for n, v in mp.vars.items())
        self.row_names = Names((n, r.keys) for n, r in mp.rows.items())

    _DISK = ("var_off", "row_off", "col_rank", "row_rank")

    def to_disk(self) -> dict[str, Any]:
        """What :meth:`from_disk` needs: the names, offsets and ranks (no per-run
        tables)."""
        return {a: getattr(self, a) for a in self._DISK}

    @classmethod
    def from_disk(cls, data: dict[str, Any], mp: MPArrays) -> CellIndex | None:
        """The index :meth:`to_disk` wrote, bound to ``mp``'s key lists; ``None`` when
        ``mp`` has other components or sizes (then build it)."""
        var_off, row_off = data["var_off"], data["row_off"]
        if list(var_off) != list(mp.vars) or list(row_off) != list(mp.rows):
            return None
        for off, comps, names in (
            (var_off, mp.vars, data["col_rank"]),
            (row_off, mp.rows, data["row_rank"]),
        ):
            o = 0
            for n, c in comps.items():
                if off[n] != o:
                    return None
                o += len(c.keys)
            if o != len(names):
                return None
        self = cls.__new__(cls)
        for a in cls._DISK:
            setattr(self, a, data[a])
        self._bind_names(mp)
        self._keys = {n: v.keys for n, v in mp.vars.items()}
        self._row_keys = {n: r.keys for n, r in mp.rows.items()}
        self._period_ids = {}
        self._var_pos = {}
        self._name_gid = {}
        self.cache = {}
        self._store = None
        return self

    def bind_store(self, folder: Any, *owners: Any) -> None:
        """Keep the tables of :meth:`table` built for ``owners`` (the run's recordings)
        in ``folder`` (the records' cache folder, whose key covers them), so the next
        run reads them; ``None`` keeps them in memory only."""
        self._store = None if folder is None else (folder, owners)

    def table(self, owner: Any, key: tuple, build: Any, disk: str | None = None) -> Any:
        """The derived table ``key`` of ``owner`` (a recording), built by ``build()``
        once per run; with a ``disk`` name and ``owner`` one of the recordings of
        :meth:`bind_store`, read from / written to ``table-<disk>.pkl`` there."""
        hit = self.cache.get(key)
        # id() of a freed recording can be reused: keep the recording in the entry
        if hit is not None and hit[0] is owner:
            return hit[1]
        path = None
        if disk is not None and self._store is not None:
            folder, owners = self._store
            if any(owner is o for o in owners):
                path = Path(folder) / f"table-{disk}.pkl"
        val = None
        if path is not None and path.exists():
            from equilibria.family.disk_cache import _load_pickle

            val = _load_pickle(path)
        if val is None:
            val = build()
            if path is not None:
                from equilibria.family.disk_cache import _save_pickle

                _save_pickle(val, path)
        self.cache[key] = (owner, val)
        return val

    def fits(self, mp: MPArrays) -> bool:
        """Whether ``mp`` has the very key lists this index was built from (a copy of
        the arrays shares them)."""
        return (
            mp.vars.keys() == self._keys.keys()
            and mp.rows.keys() == self._row_keys.keys()
            and all(mp.vars[n].keys is k for n, k in self._keys.items())
            and all(mp.rows[n].keys is k for n, k in self._row_keys.items())
        )

    def period_ids(self, kind: str, name: str, period: str, arr: Any) -> np.ndarray:
        """Positions in the family / variable ``name`` of the cells of ``period``."""
        key = (kind, name, period)
        hit = self._period_ids.get(key)
        if hit is None:
            hit = np.flatnonzero(arr.period == period).astype(np.int32)
            self._period_ids[key] = hit
        return hit

    def var_pos(self, name: str, arr: Any) -> Mapping[tuple, int]:
        if isinstance(arr.keys, PeriodKeys):
            return Positions(arr.keys)
        hit = self._var_pos.get(name)
        if hit is None:
            hit = self._var_pos[name] = {k: i for i, k in enumerate(arr.keys)}
        return hit

    def gid_of_name(self, name: str, mp: MPArrays) -> int | None:
        """Global id of the variable cell called ``name`` (``None``: no such cell)."""
        comp = name.partition("[")[0]
        table = self._name_gid.get(comp)
        if table is None:
            v = mp.vars.get(comp)
            table = {}
            if v is not None:
                off = self.var_off[comp]
                table = {self.col_names[off + i]: off + i for i in range(len(v.keys))}
            self._name_gid[comp] = table
        return table.get(name)


class SquaredIds:
    """Global ids of the rows and columns of a ``Squared`` (paired order) and the values
    captured when it was squared, so the system is built without name strings.

    ``row_gid[k]`` / ``col_gid[k]`` are ``CellIndex`` ids, -1 for a name the arrays do
    not have. ``snap`` is ``(var name, positions, values)`` per variable: the cells of
    the squared period as they were when squaring; ``snap_bounds`` is ``(lb, ub)`` of the
    same positions, variable by variable."""

    def __init__(
        self, index: CellIndex, row_gid, col_gid, snap, x0=None, snap_bounds=None
    ) -> None:
        self.index = index
        self.row_gid = np.asarray(row_gid, dtype=np.int64)
        self.col_gid = np.asarray(col_gid, dtype=np.int64)
        self.snap = snap
        self.snap_bounds = snap_bounds
        self._x0 = x0
        self._row_pos: np.ndarray | None = None
        self._col_pos: np.ndarray | None = None
        self._vals: tuple[np.ndarray, np.ndarray] | None = None

    @classmethod
    def from_names(cls, sq: Any, mp: MPArrays, index: CellIndex | None = None):
        """Ids of a ``Squared`` built some other way (names only)."""
        index = index or CellIndex(mp)
        rows = {n: i for i, n in enumerate(index.row_names)}
        cols = {n: i for i, n in enumerate(index.col_names)}
        out = cls(
            index,
            [rows.get(n, -1) for n in sq.row_names],
            [cols.get(n, -1) for n in sq.col_names],
            [],
        )
        vals = np.zeros(len(index.col_names))
        has = np.zeros(len(index.col_names), dtype=bool)
        for name, cell in sq.cells.items():
            g = cols.get(name)
            if g is not None:
                vals[g], has[g] = cell[0], True
        out._vals = (vals, has)
        out._x0 = np.array([sq.cells[n][0] for n in sq.col_names], dtype=float)
        return out

    @property
    def row_pos(self) -> np.ndarray:
        """Squared row of every global row id (-1: not a row of the system)."""
        if self._row_pos is None:
            pos = np.full(len(self.index.row_names), -1, dtype=np.int32)
            ok = self.row_gid >= 0
            pos[self.row_gid[ok]] = np.flatnonzero(ok)
            self._row_pos = pos
        return self._row_pos

    @property
    def col_pos(self) -> np.ndarray:
        """Squared column of every global variable id (-1: not a column)."""
        if self._col_pos is None:
            pos = np.full(len(self.index.col_names), -1, dtype=np.int32)
            ok = self.col_gid >= 0
            pos[self.col_gid[ok]] = np.flatnonzero(ok)
            self._col_pos = pos
        return self._col_pos

    def release(self) -> None:
        """Drop the arrays over every cell of the run; they are computed again from the
        captured values when read."""
        self._row_pos = self._col_pos = None
        if self.snap:
            self._vals = None

    def values(self) -> tuple[np.ndarray, np.ndarray]:
        """(value, present) of every global variable id at squaring time."""
        if self._vals is None:
            vals = np.zeros(len(self.index.col_names))
            has = np.zeros(len(self.index.col_names), dtype=bool)
            for name, idx, value in self.snap:
                g = self.index.var_off[name] + idx
                vals[g], has[g] = value, True
            self._vals = (vals, has)
        return self._vals

    def x0(self) -> np.ndarray:
        """Values of the squared columns; ``KeyError`` for one with no captured value."""
        if self._x0 is None:
            vals, has = self.values()
            g = self.col_gid
            ok = g >= 0
            ok[ok] = has[g[ok]]
            if not ok.all():
                k = int(np.flatnonzero(~ok)[0])
                name = self.index.col_names[g[k]] if g[k] >= 0 else f"column {k}"
                raise KeyError(f"{name}: free column missing from sq.cells")
            self._x0 = vals[g]
        return self._x0

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(lb, ub) of the squared columns; ``None`` when they were not captured for
        every one of them."""
        if self.snap_bounds is None or (self.col_gid < 0).any():
            return None
        n = len(self.index.col_names)
        lb, ub, has = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
        for (name, idx, _), (lo, up) in zip(self.snap, self.snap_bounds, strict=True):
            g = self.index.var_off[name] + idx
            lb[g], ub[g], has[g] = lo, up, True
        g = self.col_gid
        return (lb[g], ub[g]) if has[g].all() else None

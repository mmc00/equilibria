"""Cell labels computed when they are read, not stored one by one.

A variable's cells are the product of its sets, so the key of cell ``i``, the position of
a key and the name of a column follow from the sets alone. The classes here behave like
the ``list[tuple]``, ``dict[tuple, int]`` and ``list[str]`` they replace, which on a
50-region model held several gigabytes of tuples, strings and hash tables.
"""

from __future__ import annotations

import itertools
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np


class _Lazy(Sequence):
    """Equal to any sequence with the same elements in the same order."""

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, (_Lazy, list)):
            return NotImplemented
        return len(self) == len(other) and all(
            a == b for a, b in zip(self, other, strict=True)
        )

    __hash__ = None  # type: ignore[assignment]


class ProductKeys(_Lazy):
    """``list(itertools.product(*axes))``."""

    def __init__(self, axes) -> None:
        self.axes = tuple(tuple(a) for a in axes)
        self._pos = [{e: i for i, e in enumerate(a)} for a in self.axes]
        strides, n = [], 1
        for a in reversed(self.axes):
            strides.append(n)
            n *= len(a)
        self._strides = strides[::-1]
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __iter__(self) -> Iterator[tuple]:
        return itertools.product(*self.axes)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self._n))]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        out = []
        for a, s in zip(self.axes, self._strides, strict=True):
            k, i = divmod(i, s)
            out.append(a[k])
        return tuple(out)

    def find(self, key: tuple) -> int:
        """Position of ``key``, -1 when it is not a cell."""
        if len(key) != len(self._pos):
            return -1
        i = 0
        for p, e, s in zip(self._pos, key, self._strides, strict=True):
            k = p.get(e)
            if k is None:
                return -1
            i += k * s
        return i

    def __contains__(self, key: object) -> bool:
        return isinstance(key, tuple) and self.find(key) >= 0

    def codes(self, j: int) -> tuple[np.ndarray, dict[str, int]]:
        """Code of the j-th element of every key, and the element -> code map."""
        a, s = self.axes[j], self._strides[j]
        one = np.repeat(np.arange(len(a), dtype=np.int32), s)
        return np.tile(one, self._n // max(len(one), 1)), {
            str(e): i for i, e in enumerate(a)
        }


class PeriodLabels:
    """The period of every cell: each of ``periods`` ``run`` times in a row, the whole
    ``times`` over. Reads as the array of labels it replaces (``== period`` is a mask)."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, periods, run: int, times: int) -> None:
        self.periods, self.run, self.times = tuple(periods), run, times

    def __len__(self) -> int:
        return len(self.periods) * self.run * self.times

    def _spread(self, of_period: np.ndarray) -> np.ndarray:
        return np.tile(np.repeat(of_period, self.run), self.times)

    def __eq__(self, period: object) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        return self._spread(np.array([p == period for p in self.periods], dtype=bool))

    def __ne__(self, period: object) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        return ~(self == period)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return self._spread(np.array(self.periods, dtype=object))

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, (int, np.integer)):
            return self.periods[(int(i) // self.run) % len(self.periods)]
        codes = self._spread(np.arange(len(self.periods), dtype=np.int8))[i]
        return np.array(self.periods, dtype=object)[codes]

    def __iter__(self) -> Iterator[str]:
        return iter(np.asarray(self).tolist())


class PeriodKeys(ProductKeys):
    """The cells of a variable in every period, the period last (and fastest)."""

    def __init__(self, axes, periods) -> None:
        super().__init__([*axes, periods])
        self.bodies = ProductKeys(axes)
        self.periods = tuple(periods)

    def period_array(self) -> PeriodLabels:
        return PeriodLabels(self.periods, 1, len(self.bodies))

    def positions(self, period: str) -> Mapping[tuple, int]:
        if period not in self.periods:
            return {}
        return Positions(self.bodies, len(self.periods), self.periods.index(period))


class RowKeys(_Lazy):
    """The recorded rows of an equation in every period, the period last (and slowest).
    The index tuples are the ones the records hold."""

    def __init__(self, bodies: list[tuple], periods) -> None:
        self.bodies = bodies
        self.periods = tuple(periods)
        self._table: dict[tuple, int] | None = None

    def __len__(self) -> int:
        return len(self.bodies) * len(self.periods)

    def __iter__(self) -> Iterator[tuple]:
        return ((*k, t) for t in self.periods for k in self.bodies)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        t, k = divmod(i, len(self.bodies))
        return (*self.bodies[k], self.periods[t])

    def find(self, body: tuple) -> int:
        if self._table is None:
            self._table = {k: i for i, k in enumerate(self.bodies)}
        return self._table.get(body, -1)

    def period_array(self) -> PeriodLabels:
        return PeriodLabels(self.periods, len(self.bodies), 1)

    def positions(self, period: str) -> Mapping[tuple, int]:
        if period not in self.periods:
            return {}
        return Positions(
            self.bodies, 1, self.periods.index(period) * len(self.bodies), self.find
        )


class Positions(Mapping):
    """``{key: start + step * position}`` of a sequence of keys."""

    def __init__(self, keys: Any, step: int = 1, start: int = 0, find=None) -> None:
        self.cells, self.step, self.start = keys, step, start
        self._find = find or keys.find

    def __getitem__(self, key: tuple) -> int:
        i = self._find(key)
        if i < 0:
            raise KeyError(key)
        return self.start + self.step * i

    def get(self, key: Any, default: Any = None) -> Any:
        i = self._find(key)
        return default if i < 0 else self.start + self.step * i

    def __contains__(self, key: object) -> bool:
        return self._find(key) >= 0

    def __iter__(self) -> Iterator[tuple]:
        return iter(self.cells)

    def __len__(self) -> int:
        return len(self.cells)

    def array(self) -> np.ndarray:
        n = len(self.cells)
        return np.arange(n, dtype=np.intp) * self.step + self.start


class Names(_Lazy):
    """``comp[a,b,...]`` of every cell of several components, one after the other."""

    def __init__(self, parts) -> None:
        self.parts = [(comp, keys) for comp, keys in parts if len(keys)]
        self._start = [0]
        for _, keys in self.parts:
            self._start.append(self._start[-1] + len(keys))

    def __len__(self) -> int:
        return self._start[-1]

    def __iter__(self) -> Iterator[str]:
        for comp, keys in self.parts:
            pre = comp + "["
            for k in keys:
                yield pre + ",".join(k) + "]" if k else comp

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        p = bisect_right(self._start, i) - 1
        comp, keys = self.parts[p]
        k = keys[int(i) - self._start[p]]
        return f"{comp}[{','.join(k)}]" if k else comp

    def ranks(self) -> np.ndarray:
        """Position of every name in ``sorted(names)`` (Python's string order), from the
        order of the labels of each set, without writing the names."""
        out = np.empty(len(self), dtype=np.int32)
        blocks = []
        for p, (comp, keys) in enumerate(self.parts):
            place = _key_places(keys)
            if place is None:
                return _string_ranks(list(self))
            blocks.append((comp + "[" if keys[0] else comp, p, place))
        blocks.sort(key=lambda b: b[0])
        at = 0
        for _, p, place in blocks:
            out[self._start[p] : self._start[p + 1]] = place + at
            at += len(place)
        return out


def _string_ranks(names: list[str]) -> np.ndarray:
    order = sorted(range(len(names)), key=names.__getitem__)
    rank = np.empty(len(names), dtype=np.int32)
    rank[np.asarray(order, dtype=np.int64)] = np.arange(len(names), dtype=np.int32)
    return rank


def _label_order(labels: list[str], last: bool) -> np.ndarray | None:
    """Rank of each label as part of a name, where a ``,`` (or the final ``]``) follows
    it; ``None`` when a label has one of those itself (the name order is then not the
    order of its parts)."""
    if any("," in x or "]" in x for x in labels) or len(set(labels)) != len(labels):
        return None
    return _string_ranks([x + ("]" if last else ",") for x in labels]).astype(np.int64)


def _key_places(keys: Any) -> np.ndarray | None:
    """Place of each key of one component in the order of their names; ``None`` when it
    has to be read off the names."""
    if isinstance(keys, ProductKeys):
        out = np.zeros(1, dtype=np.int64)
        for j, axis in enumerate(keys.axes):
            order = _label_order([str(a) for a in axis], j == len(keys.axes) - 1)
            if order is None:
                return None
            out = np.add.outer(out * len(axis), order).ravel()
        return out
    if isinstance(keys, RowKeys):
        bodies, periods = keys.bodies, list(keys.periods)
        width = len(bodies[0])
        if any(len(b) != width for b in bodies):
            return None
        code = np.zeros(len(bodies), dtype=np.int64)
        size = 1
        for j in range(width):
            labels = {b[j]: None for b in bodies}
            order = _label_order([str(x) for x in labels], False)
            size *= len(labels)
            if order is None or size > 2**52:
                return None
            rank = dict(zip(labels, order.tolist(), strict=True))
            code = code * len(labels) + np.fromiter(
                (rank[b[j]] for b in bodies), dtype=np.int64, count=len(bodies)
            )
        order = _label_order(periods, True)
        if order is None:
            return None
        full = np.add.outer(order, code * len(periods)).ravel()
        place = np.empty(len(full), dtype=np.int64)
        place[np.argsort(full, kind="stable")] = np.arange(len(full))
        return place
    return _string_ranks([",".join(k) + "]" for k in keys]).astype(np.int64)


class Joined(_Lazy):
    """``",".join(key)`` of every key."""

    def __init__(self, keys: Sequence[tuple]) -> None:
        self.keys = keys

    def __len__(self) -> int:
        return len(self.keys)

    def __iter__(self) -> Iterator[str]:
        return (",".join(str(i) for i in k) for k in self.keys)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return ",".join(str(e) for e in self.keys[i])


class Picked(_Lazy):
    """``[names[i] for i in ids]``."""

    def __init__(self, names: Sequence[str], ids: np.ndarray) -> None:
        self.names, self.ids = names, ids

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator[str]:
        return (self.names[i] for i in self.ids.tolist())

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self.names[j] for j in self.ids[i].tolist()]
        return self.names[int(self.ids[i])]

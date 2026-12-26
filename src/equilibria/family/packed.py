"""The recorded equations of a family as arrays instead of expression trees.

A family has a few shapes repeated over many cells, so its trees are the shapes plus, per
row, the leaves and constants in DFS order. ``PackedRecords`` keeps that and behaves like
the ``[(index, Residual), ...]`` list it was made from: a row's tree is built again, equal
to the recorded one, when somebody reads its ``lhs`` or ``rhs``. On a 50-region model the
trees were 20 million objects.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from equilibria.family.recorder import Node, Residual, rebuild, signature


class PackedResidual(Residual):
    """A row of a :class:`PackedRecords`; its sides are built when read."""

    __slots__ = ("_recs", "_row")

    def __init__(self, recs: PackedRecords, row: int) -> None:
        self._recs, self._row = recs, row

    @property
    def lhs(self) -> Any:  # ty: ignore[incompatible-property-override]
        return self._recs.sides(self._row)[0]

    @property
    def rhs(self) -> Any:  # ty: ignore[incompatible-property-override]
        return self._recs.sides(self._row)[1]

    def __reduce__(self):
        return (Residual, self._recs.sides(self._row))


class PackedRecords(Sequence):
    def __init__(self, records: Sequence[tuple[tuple, Residual]]) -> None:
        self.idx = [idx for idx, _ in records]
        self.vars: list[str] = []
        self.scalar: list[bool] = []
        self.shapes: list[tuple] = []
        code_of: dict[str, int] = {}
        shape_of: dict[tuple, int] = {}
        shape, code, flat, level, const = [], [], [], [], []
        nv, nc = [0], [0]
        for _, res in records:
            keys = []
            for side in (res.lhs, res.rhs):
                nodes: list[Node] = []
                key, _leaves, consts = signature(side, nodes)
                keys.append(key)
                for n in nodes:
                    v, f, x, scalar = n.args
                    c = code_of.get(v)
                    if c is None:
                        c = code_of[v] = len(code_of)
                        self.scalar.append(scalar)
                    code.append(c)
                    flat.append(f)
                    level.append(x)
                const.extend(consts)
            k = tuple(keys)
            s = shape_of.get(k)
            if s is None:
                s = shape_of[k] = len(shape_of)
            shape.append(s)
            nv.append(len(code))
            nc.append(len(const))
        self.vars = list(code_of)
        self.shapes = list(shape_of)
        self.shape = np.asarray(shape, dtype=np.int32)
        self.code = np.asarray(code, dtype=np.int16)
        self.flat = np.asarray(flat, dtype=np.int32)
        self.level = np.asarray(level, dtype=float)
        self.const = np.asarray(const, dtype=float)
        self.nv = np.asarray(nv, dtype=np.int64)
        self.nc = np.asarray(nc, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.idx)

    def __iter__(self) -> Iterator[tuple[tuple, Residual]]:
        return ((idx, PackedResidual(self, k)) for k, idx in enumerate(self.idx))

    def __getitem__(self, k: Any) -> Any:
        if isinstance(k, slice):
            return [self[j] for j in range(*k.indices(len(self)))]
        k = range(len(self))[k]
        return self.idx[k], PackedResidual(self, k)

    def sides(self, k: int) -> tuple[Any, Any]:
        a, b = int(self.nv[k]), int(self.nv[k + 1])
        leaves = iter(
            [
                (self.vars[c], f, x, self.scalar[c])
                for c, f, x in zip(
                    self.code[a:b].tolist(),
                    self.flat[a:b].tolist(),
                    self.level[a:b].tolist(),
                    strict=True,
                )
            ]
        )
        consts = iter(self.const[int(self.nc[k]) : int(self.nc[k + 1])].tolist())
        lhs, rhs = self.shapes[self.shape[k]]
        return rebuild(lhs, leaves, consts), rebuild(rhs, leaves, consts)


__all__ = ["PackedRecords", "PackedResidual"]

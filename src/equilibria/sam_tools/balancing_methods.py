"""The methods that balance a table, all of them a :class:`Balancer`::

    GRAS().balance(sam).table  # a Sam or a SAM
    GRAS().balance(mip).table  # a MIPData

The table knows which totals it must meet (its ``balance_with``) and the method knows how
to reach them, so a new method works on every table and a new table with every method.

A method finds one factor per row and one per column so that the matrix adds up to the
totals it is given. The parent does what is common: the passes, when to stop and the
result. A method says only how it finds a factor and how it applies them:

- :class:`RAS`: every cell is multiplied by its two factors. For matrices without
  negative cells.
- :class:`GRAS`: a negative cell is divided by them. For matrices with negative cells.
- :class:`SignedRAS`: a negative cell is multiplied too. What the MIP functions use.
- :class:`FilledRAS`: RAS with a tiny number in the empty cells.
- :class:`IPFP`: RAS on the cells that a mask allows.

To add a method, write a class with a ``name`` and a ``factors``, and what else it changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Generic, Protocol, TypeVar

import numpy as np


@dataclass(frozen=True)
class BalancedMatrix:
    """What a method returns. ``gap`` is the largest distance to a total."""

    matrix: np.ndarray
    iterations: int
    converged: bool
    gap: float


T = TypeVar("T")


@dataclass(frozen=True)
class BalancedTable(Generic[T]):
    """A balanced copy of a table and how it got there. ``gap`` is the largest distance
    between what an account receives and what it pays."""

    table: T
    method: str
    iterations: int
    gap_before: float
    gap_after: float


class Balanceable(Protocol[T]):
    """A table that a method can balance."""

    def balance_with(
        self, method: Balancer, *, max_iterations: int, tolerance: float
    ) -> BalancedTable[T]: ...


class Balancer(ABC):
    """Scales the rows and the columns of a matrix, in turns, until it adds up to the
    totals of both."""

    name: ClassVar[str]

    def balance(
        self,
        table: Balanceable[T],
        *,
        max_iterations: int = 2000,
        tolerance: float = 1e-9,
    ) -> BalancedTable[T]:
        """Balance a ``Sam``, a ``SAM`` or a ``MIPData``. ``table`` is not changed. It is a
        ``ValueError`` that names the accounts when the result does not balance."""
        return table.balance_with(
            self, max_iterations=max_iterations, tolerance=tolerance
        )

    def scale(
        self,
        matrix: np.ndarray,
        row_targets: np.ndarray,
        col_targets: np.ndarray,
        *,
        max_iterations: int = 2000,
        tolerance: float = 1e-8,
    ) -> BalancedMatrix:
        """Scale ``matrix``, which is not changed, to the two sets of totals."""
        seed = self.prepare(np.asarray(matrix, dtype=float))
        rows, cols = np.ones(seed.shape[0]), np.ones(seed.shape[1])
        scaled, gap = seed, float("inf")
        for step in range(1, max_iterations + 1):
            rows = self.factors(seed, rows, cols, row_targets)
            cols = self.factors(seed.T, cols, rows, col_targets)
            # Only their product counts. Without this one side may grow without end.
            size = rows.max(initial=0.0)
            if size > 0.0:
                rows, cols = rows / size, cols * size
            scaled = self.apply(seed, rows, cols)
            gap = max(
                float(np.abs(scaled.sum(axis=1) - row_targets).max()),
                float(np.abs(scaled.sum(axis=0) - col_targets).max()),
            )
            if gap <= tolerance:
                return BalancedMatrix(scaled, step, True, gap)
        return BalancedMatrix(scaled, max_iterations, False, gap)

    def prepare(self, matrix: np.ndarray) -> np.ndarray:
        """The matrix the passes start from."""
        return matrix

    @abstractmethod
    def factors(
        self, seed: np.ndarray, own: np.ndarray, other: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        """The new factors of the rows of ``seed``, from the ones they have (``own``) and
        the ones of the columns (``other``). For the columns it gets ``seed`` turned."""

    def apply(self, seed: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """The matrix with its factors."""
        return seed * rows[:, None] * cols[None, :]


class RAS(Balancer):
    """Every cell is multiplied by the factors of its row and its column. The result is
    the matrix with those totals that is closest to the first one in entropy, measured on
    the flows.

    Origin: Stone and Brown (1962), *A Computable Model of Economic Growth*; Bacharach
    (1965), "Estimating Nonnegative Matrices from Marginal Data", International Economic
    Review 6(3), https://doi.org/10.2307/2525582, and (1970), *Biproportional Matrices and
    Input-Output Change*, Cambridge University Press.
    Same formula as: ``ras`` of the R package ioanalysis."""

    name = "ras"
    smallest_total: ClassVar[float] = 1e-12  # a row below it keeps its factor

    def factors(
        self, seed: np.ndarray, own: np.ndarray, other: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        totals = own * (seed @ other)
        new = own.copy()
        some = totals > self.smallest_total
        new[some] *= targets[some] / totals[some]
        return new


class GRAS(Balancer):
    """A positive cell is multiplied by its two factors and a negative one is divided by
    them, so every sign is kept. Without negative cells it is RAS.

    Origin: Junius and Oosterhaven (2003), "The Solution of Updating or Regionalizing a
    Matrix with both Positive and Negative Entries", Economic Systems Research 15(1),
    87-96, https://doi.org/10.1080/0953531032000056954. The form here is the later one:
    Lenzen, Wood and Gallego (2007), "Some Comments on the GRAS Method", 19(4), 461-465,
    https://doi.org/10.1080/09535310701698613, and Temurshoev, Miller and Bouwmeester
    (2013), "A Note on the GRAS Method", 25(3), 361-367,
    https://doi.org/10.1080/09535314.2012.746645, which adds the rows without positive
    cells. It minimises ``sum |x| (ln(x / a) - 1)``, and leaves alone a matrix that has
    its totals. The first form, without the ``- 1``, gives other numbers and changes such
    a matrix.
    Same formula as: ``doGRAS`` of zauster/riot, ``ras_method`` of
    oi-analytics/argentina-transport, amrofi/gras and ooopiea/ICIO-PPP-GRAS on GitHub."""

    name = "gras"

    def factors(
        self, seed: np.ndarray, own: np.ndarray, other: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        """The ``f`` with ``plus * f - minus / f = target``."""
        plus = np.maximum(seed, 0.0) @ other
        # A factor is zero only where every cell is positive: nothing to divide there.
        turned = np.divide(1.0, other, out=np.zeros_like(other), where=other > 0.0)
        minus = np.maximum(-seed, 0.0) @ turned
        root = np.sqrt(targets**2 + 4.0 * plus * minus)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.where(
                plus > 0.0, (targets + root) / (2.0 * plus), -minus / targets
            )
        empties = (plus > 0.0) & (minus == 0.0) & (targets == 0.0)
        return np.where((np.isfinite(new) & (new > 0.0)) | empties, new, own)

    def apply(self, seed: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        both = np.outer(rows, cols)
        negative = seed < 0.0
        return np.divide(seed, both, out=seed * both, where=negative)


class SignedRAS(Balancer):
    """RAS on a matrix with negative cells: they are multiplied by the factors too, and
    the factors are taken as positive. It is not GRAS, and it may not converge.

    Origin: ``balance_mip_methods.py`` of cge_babel. It is not from a publication that we
    know of, and is here to repeat the results of ``gras_balance``."""

    name = "signed_ras"
    smallest_total: ClassVar[float] = 1e-10

    def factors(
        self, seed: np.ndarray, own: np.ndarray, other: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        totals = own * (seed @ other)
        new = own.copy()
        some = np.abs(totals) > self.smallest_total
        new[some] *= np.abs(targets[some] / totals[some])
        return new


class FilledRAS(RAS):
    """RAS where an empty or negative cell starts at 1e-10, so that it can grow.

    Origin: the option ``entropy`` of the MIP functions. RAS is an entropy method on the
    flows (Bacharach, 1970). It is **not** the cross entropy of Robinson, Cattaneo and
    El-Said (2001), https://doi.org/10.1080/09535310120026247, which measures the entropy
    of the column coefficients and lets the totals have an error: ``cesam`` in the GAMS
    model library. That one gives other numbers and is not in this module."""

    name = "filled_ras"
    smallest_total: ClassVar[float] = 1e-10

    def prepare(self, matrix: np.ndarray) -> np.ndarray:
        return np.maximum(matrix, 1e-10)


class IPFP(RAS):
    """RAS on the cells of ``support``: the others are zero, and an allowed cell starts at
    ``smallest_cell`` or more, so that it can grow.

    Origin: Deming and Stephan (1940), "On a Least Squares Adjustment of a Sampled
    Frequency Table When the Expected Marginal Totals are Known", The Annals of
    Mathematical Statistics 11(4), 427-444, https://doi.org/10.1214/aoms/1177731829. The
    mask is how ``pep_sam_compat`` keeps some flows at zero.
    Same formula as: ``ipfn`` of Dirguis/ipfn and ``Ipfp`` of the R package mipfp."""

    name = "ipfp"
    smallest_total: ClassVar[float] = 0.0

    def __init__(self, support: np.ndarray, smallest_cell: float = 1e-9) -> None:
        self.support = support
        self.smallest_cell = smallest_cell

    def prepare(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.shape != self.support.shape:
            raise ValueError("seed/support shape mismatch")
        return np.where(self.support, np.maximum(matrix, self.smallest_cell), 0.0)

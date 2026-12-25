"""Balancing primitives for SAM and MIP matrices.

This module provides matrix balancing algorithms commonly used in economic modeling:
- RAS: Classic iterative proportional fitting for non-negative matrices
- GRAS: Generalized RAS for matrices with negative values (Junius & Oosterhaven 2003)
- MIP balancing: Methods for balancing Input-Output matrices with multiple constraints

System of Equations for MIP Balancing:
1. Domestic product balance: X = Z_d @ 1 + F_d
2. Import balance: M = Z_m @ 1 + F_m
3. Industry balance: X = Z_d.T @ 1 + Z_m.T @ 1 + VA
4. Aggregate identity: sum(F_d) = sum(VA) + sum(Z_m)

Note: Supply-Demand balance (per product) is mathematically incompatible with
constraints 1-3 when IMP_F > 0. See bolivia_mip_technical_report.md for proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from equilibria.sam_tools.balancing_methods import (
    GRAS,
    RAS,
    BalancedMatrix,
    BalancedTable,
    Balancer,
    CrossEntropy,
    SignedRAS,
)
from equilibria.sam_tools.enums import RASMode

T = TypeVar("T")

ROUNDING = 1e-12  # of the largest account total


class RASBalanceResult(BaseModel):
    """Result payload for one RAS balancing run."""

    matrix: pd.DataFrame
    target_totals: np.ndarray
    max_diff_before: float
    max_diff_after: float
    iterations: int
    converged: bool
    ras_type: str
    method: str

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def as_table(self, table: T) -> BalancedTable[T]:
        """These diagnostics with ``table``, the balanced copy."""
        return BalancedTable(
            table,
            self.method,
            self.iterations,
            self.max_diff_before,
            self.max_diff_after,
        )


class RASBalancer(BaseModel):
    """RAS balancer with interchangeable target modes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def resolve_ras_type(self, ras_type: str | None) -> RASMode:
        """Return the normalized ``RASMode`` for a user-provided mode string."""
        return RASMode.from_alias(ras_type)

    def _build_targets(
        self,
        row_totals: np.ndarray,
        col_totals: np.ndarray,
        ras_type: RASMode,
    ) -> np.ndarray:
        """Build per-account target totals according to the selected RAS mode."""
        if ras_type == RASMode.ARITHMETIC:
            return 0.5 * (row_totals + col_totals)
        if ras_type == RASMode.ROW:
            return row_totals.copy()
        if ras_type == RASMode.COLUMN:
            return col_totals.copy()

        raw = np.sqrt(np.maximum(row_totals, 0.0) * np.maximum(col_totals, 0.0))
        raw_sum = float(raw.sum())
        total = float(row_totals.sum())
        if raw_sum <= 0.0 or total <= 0.0:
            return raw
        return raw * (total / raw_sum)

    def balance_dataframe(
        self,
        matrix_df: pd.DataFrame,
        *,
        ras_type: str = RASMode.ARITHMETIC.value,
        max_iterations: int = 200,
        tolerance: float = 1e-9,
        method: Balancer | None = None,
    ) -> RASBalanceResult:
        """Scale the matrix until each account receives what it pays, and return it with
        diagnostics. Without a ``method`` it is RAS, or GRAS when the matrix has negative
        cells (a fall in stocks, a deficit): RAS does not converge on them, and took a SAM
        that balanced out of balance."""
        sam = matrix_df.to_numpy(copy=True, dtype=float)
        if sam.ndim != 2 or sam.shape[0] != sam.shape[1]:
            raise ValueError("RAS balancing requires a square matrix")

        row_totals = sam.sum(axis=1)
        col_totals = sam.sum(axis=0)
        mode = self.resolve_ras_type(ras_type)
        target = self._build_targets(row_totals, col_totals, mode)
        if method is None:
            method = GRAS() if bool((sam < 0.0).any()) else RAS()

        before = float(np.max(np.abs(row_totals - col_totals))) if sam.size else 0.0
        # A gap of rounding size is a balanced matrix: the totals of a national SAM are
        # sums of numbers of 1e8, which an absolute tolerance of 1e-9 cannot ask for.
        largest = float(np.max(np.abs(target))) if sam.size else 0.0
        limit = max(tolerance, ROUNDING * largest)
        after, iterations, converged = before, 0, before <= limit
        if not converged:
            result = method.scale(
                sam, target, target, max_iterations=max_iterations, tolerance=limit
            )
            sam, iterations = result.matrix, result.iterations
            converged = result.converged
            after = float(np.max(np.abs(sam.sum(axis=1) - sam.sum(axis=0))))

        return RASBalanceResult(
            matrix=pd.DataFrame(sam, index=matrix_df.index, columns=matrix_df.columns),
            target_totals=target,
            max_diff_before=before,
            max_diff_after=after,
            iterations=iterations,
            converged=converged,
            ras_type=mode.value,
            method=method.name,
        )


# =============================================================================
# Low-level RAS and GRAS algorithms
# =============================================================================


def ras_balance(
    M: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> tuple[np.ndarray, int, bool]:
    """Classic RAS algorithm for non-negative matrices.

    Iteratively scales rows and columns to match target totals while
    preserving the structure of the original matrix.

    Args:
        M: Initial non-negative matrix (n x m)
        row_targets: Target row sums (n,)
        col_targets: Target column sums (m,)
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        Tuple of (balanced_matrix, iterations, converged)

    Example:
        >>> M = np.array([[1, 2], [3, 4]])
        >>> r = np.array([5, 5])
        >>> c = np.array([4, 6])
        >>> M_bal, iters, conv = ras_balance(M, r, c)
        >>> assert np.allclose(M_bal.sum(axis=1), r)
        >>> assert np.allclose(M_bal.sum(axis=0), c)
    """
    result = RAS().scale(
        M, row_targets, col_targets, max_iterations=max_iter, tolerance=tol
    )
    return result.matrix, result.iterations, result.converged


def gras_balance(
    M: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> tuple[np.ndarray, int, bool]:
    """RAS for matrices with negative values: :class:`SignedRAS`.

    Despite its name it is not the published GRAS, which divides a negative cell by the
    factors (:class:`GRAS`): this one multiplies it. It matches
    cge_babel/balance_mip_methods.py.

    Args:
        M: Initial matrix (can have negative values) (n x m)
        row_targets: Target row sums (n,)
        col_targets: Target column sums (m,)
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        Tuple of (balanced_matrix, iterations, converged)

    Example:
        >>> M = np.array([[1, -2], [3, 4]])
        >>> r = np.array([5, 5])
        >>> c = np.array([6, 4])
        >>> M_bal, iters, conv = gras_balance(M, r, c)
        >>> assert np.allclose(M_bal.sum(axis=1), r, atol=1e-6)
    """
    result = SignedRAS().scale(
        M, row_targets, col_targets, max_iterations=max_iter, tolerance=tol
    )
    return result.matrix, result.iterations, result.converged


# =============================================================================
# MIP Balancing Result and Methods
# =============================================================================


@dataclass
class MIPBalanceResult:
    """Result of MIP balancing operation.

    Attributes:
        Z_d: Balanced domestic intermediate consumption matrix
        Z_m: Import intermediate consumption (unchanged)
        F_d: Balanced domestic final demand
        F_m: Import final demand (unchanged)
        VA: Value added (unchanged)
        X: Production totals (unchanged)
        error_product: Max product balance error after balancing
        error_industry: Max industry balance error after balancing
        error_pib: PIB identity error (|VA - (F_d - IMP_F)|)
        iterations: Number of iterations used
        converged: Whether algorithm converged
        method: Name of balancing method used
    """

    Z_d: np.ndarray
    Z_m: np.ndarray
    F_d: np.ndarray
    F_m: np.ndarray
    VA: np.ndarray
    X: np.ndarray
    error_product: float
    error_industry: float
    error_pib: float
    iterations: int
    converged: bool
    method: str


def _compute_mip_errors(
    Z_d: np.ndarray,
    Z_m: np.ndarray,
    F_d: np.ndarray,
    F_m: np.ndarray,
    VA: np.ndarray,
    X: np.ndarray,
) -> tuple[float, float, float]:
    """Compute MIP balance errors (sum of absolute deviations).

    This uses SUM of absolute errors (not MAX) to match standard MIP
    balancing conventions and allow comparison with cge_babel methods.

    Returns:
        Tuple of (product_error_sum, industry_error_sum, pib_error)
    """
    # Product balance: X = Z_d @ 1 + F_d (domestic only)
    product_supply = X
    product_demand = (
        Z_d.sum(axis=1) + F_d.sum(axis=1) if F_d.ndim > 1 else Z_d.sum(axis=1) + F_d
    )
    error_product = float(np.abs(product_supply - product_demand).sum())

    # Industry balance: X = Z_d.T @ 1 + Z_m.T @ 1 + VA
    industry_output = X
    industry_input = Z_d.sum(axis=0) + Z_m.sum(axis=0) + VA.sum(axis=0)
    error_industry = float(np.abs(industry_output - industry_input).sum())

    # PIB identity: sum(VA) = sum(F_d) - sum(IMP_F)
    pib_production = float(VA.sum())
    imp_f_total = float(F_m.sum())
    f_d_total = float(F_d.sum())
    pib_expenditure = f_d_total - imp_f_total
    error_pib = abs(pib_production - pib_expenditure)

    return error_product, error_industry, error_pib


class MIPBlocks:
    """A copy of the blocks of a MIP, as numbers."""

    def __init__(self, *blocks: np.ndarray) -> None:
        copies = [block.astype(float).copy() for block in blocks]
        self.Z_d, self.Z_m, self.F_d, self.F_m, self.VA, self.X = copies

    def industry_targets(self) -> np.ndarray:
        """The column totals of Z_d: industry balance (X = Z_d + Z_m + VA)."""
        return np.maximum(self.X - self.VA.sum(axis=0) - self.Z_m.sum(axis=0), 0)

    def result(
        self, Z_d: np.ndarray, F_d: np.ndarray, balanced: BalancedMatrix, name: str
    ) -> MIPBalanceResult:
        """The result with the two blocks that change."""
        rest = (self.F_m, self.VA, self.X)
        product, industry, pib = _compute_mip_errors(Z_d, self.Z_m, F_d, *rest)
        return MIPBalanceResult(
            Z_d=Z_d,
            Z_m=self.Z_m,
            F_d=F_d,
            F_m=self.F_m,
            VA=self.VA,
            X=self.X,
            error_product=product,
            error_industry=industry,
            error_pib=pib,
            iterations=balanced.iterations,
            converged=balanced.converged,
            method=name,
        )


def balance_mip_in_sequence(
    mip: MIPBlocks, method: Balancer, name: str, max_iter: int, tol: float
) -> MIPBalanceResult:
    """Balance Z_d, and then F_d is what is left of the production."""
    cols = mip.industry_targets()
    rows = np.maximum(mip.X - mip.F_d.sum(axis=1), 0)  # product balance: X = Z_d + F_d
    if rows.sum() > 0:
        rows = rows * (cols.sum() / rows.sum())
    balanced = method.scale(mip.Z_d, rows, cols, max_iterations=max_iter, tolerance=tol)
    # Same formula as cge_babel/balance_mip_methods.py
    left = mip.X - balanced.matrix.sum(axis=1)
    shares = mip.F_d / (mip.F_d.sum(axis=1, keepdims=True) + 1e-10)
    return mip.result(balanced.matrix, shares * left[:, np.newaxis], balanced, name)


def _balance_mip_at_once(
    mip: MIPBlocks, method: Balancer, name: str, max_iter: int, tol: float
) -> MIPBalanceResult:
    """Balance [Z_d | F_d] together: F_d keeps its column totals, up to the scale."""
    if mip.F_d.ndim == 1:
        mip.F_d = mip.F_d.reshape(-1, 1)
    if mip.F_m.ndim == 1:
        mip.F_m = mip.F_m.reshape(-1, 1)
    cols = np.concatenate([mip.industry_targets(), mip.F_d.sum(axis=0)])
    if cols.sum() > 0:
        cols = cols * (mip.X.sum() / cols.sum())
    balanced = method.scale(
        np.hstack([mip.Z_d, mip.F_d]),
        mip.X,
        cols,
        max_iterations=max_iter,
        tolerance=tol,
    )
    n = len(mip.X)
    return mip.result(balanced.matrix[:, :n], balanced.matrix[:, n:], balanced, name)


def balance_mip_ras(
    Z_d: np.ndarray,
    Z_m: np.ndarray,
    F_d: np.ndarray,
    F_m: np.ndarray,
    VA: np.ndarray,
    X: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> MIPBalanceResult:
    """Balance MIP using sequential RAS.

    This method balances the Z_d matrix first, then recalculates F_d as
    a residual to satisfy the product balance exactly.

    Algorithm:
    1. Calculate column targets for Z_d: X - VA - Z_m.sum(axis=0) (industry balance)
    2. Calculate row targets for Z_d: X - F_d.sum(axis=1) (product balance)
    3. Scale row targets to match column targets sum
    4. Apply RAS to balance Z_d
    5. Recalculate F_d as residual: F_d_row = X - Z_d.sum(axis=1)

    This ensures:
    - Product balance error = 0 (Z_d.sum(axis=1) + F_d.sum(axis=1) = X)
    - Industry balance error = 0 (Z_d.sum(axis=0) + Z_m.sum(axis=0) + VA.sum(axis=0) = X)

    Args:
        Z_d: Domestic intermediate consumption (n x n)
        Z_m: Import intermediate consumption (n x n)
        F_d: Domestic final demand (n x k) or (n,)
        F_m: Import final demand (n x k) or (n,)
        VA: Value added (v x n) where v = number of VA components
        X: Production totals (n,)
        max_iter: Maximum RAS iterations
        tol: Convergence tolerance

    Returns:
        MIPBalanceResult with balanced matrices
    """
    blocks = MIPBlocks(Z_d, Z_m, F_d, F_m, VA, X)
    return balance_mip_in_sequence(blocks, RAS(), "ras", max_iter, tol)


def balance_mip_gras(
    Z_d: np.ndarray,
    Z_m: np.ndarray,
    F_d: np.ndarray,
    F_m: np.ndarray,
    VA: np.ndarray,
    X: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> MIPBalanceResult:
    """Balance MIP using sequential GRAS.

    Similar to balance_mip_ras but uses GRAS for matrices that may
    contain negative values (e.g., inventory changes in final demand).

    Algorithm:
    1. Calculate column targets for Z_d: X - VA - Z_m.sum(axis=0) (industry balance)
    2. Calculate row targets for Z_d: X - F_d.sum(axis=1) (product balance)
    3. Scale row targets to match column targets sum
    4. Apply GRAS to balance Z_d
    5. Recalculate F_d as residual: F_d_row = X - Z_d.sum(axis=1)

    Args:
        Z_d: Domestic intermediate consumption (n x n)
        Z_m: Import intermediate consumption (n x n)
        F_d: Domestic final demand (n x k) or (n,)
        F_m: Import final demand (n x k) or (n,)
        VA: Value added (v x n) where v = number of VA components
        X: Production totals (n,)
        max_iter: Maximum GRAS iterations
        tol: Convergence tolerance

    Returns:
        MIPBalanceResult with balanced matrices
    """
    blocks = MIPBlocks(Z_d, Z_m, F_d, F_m, VA, X)
    return balance_mip_in_sequence(blocks, SignedRAS(), "gras", max_iter, tol)


def balance_mip_sut_ras(
    Z_d: np.ndarray,
    Z_m: np.ndarray,
    F_d: np.ndarray,
    F_m: np.ndarray,
    VA: np.ndarray,
    X: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> MIPBalanceResult:
    """Balance MIP using SUT-RAS simultaneous approach.

    This method treats the MIP as an extended Supply-Use Table and
    balances [Z_d | F_d] simultaneously using GRAS.

    Algorithm:
    1. Create extended matrix [Z_d | F_d]
    2. Row targets: X (production per product)
    3. Column targets: [X - VA - Z_m (industry), F_d column sums (scaled)]
    4. Scale column targets to match row targets sum
    5. Apply GRAS to extended matrix
    6. Extract balanced Z_d and F_d

    Args:
        Z_d: Domestic intermediate consumption (n x n)
        Z_m: Import intermediate consumption (n x n)
        F_d: Domestic final demand (n x k) or (n,)
        F_m: Import final demand (n x k) or (n,)
        VA: Value added (v x n) where v = number of VA components
        X: Production totals (n,)
        max_iter: Maximum GRAS iterations
        tol: Convergence tolerance

    Returns:
        MIPBalanceResult with balanced matrices
    """
    blocks = MIPBlocks(Z_d, Z_m, F_d, F_m, VA, X)
    return _balance_mip_at_once(blocks, SignedRAS(), "sut_ras", max_iter, tol)


def balance_mip_entropy(
    Z_d: np.ndarray,
    Z_m: np.ndarray,
    F_d: np.ndarray,
    F_m: np.ndarray,
    VA: np.ndarray,
    X: np.ndarray,
    *,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> MIPBalanceResult:
    """Balance MIP using Cross-Entropy minimization.

    This method minimizes the cross-entropy distance from the original
    matrix. Similar to SUT-RAS but using cross-entropy formulation.

    Algorithm:
    1. Create extended matrix [Z_d | F_d]
    2. Row targets: X (production per product)
    3. Column targets: [X - VA - Z_m (industry), F_d column sums (scaled)]
    4. Apply cross-entropy balancing
    5. Extract balanced Z_d and F_d

    Args:
        Z_d: Domestic intermediate consumption (n x n)
        Z_m: Import intermediate consumption (n x n)
        F_d: Domestic final demand (n x k) or (n,)
        F_m: Import final demand (n x k) or (n,)
        VA: Value added (v x n) where v = number of VA components
        X: Production totals (n,)
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        MIPBalanceResult with balanced matrices

    References:
        Robinson, S., Cattaneo, A., & El-Said, M. (2001). "Updating and
        Estimating a Social Accounting Matrix Using Cross Entropy Methods."
        Economic Systems Research, 13(1), 47-64.
    """
    blocks = MIPBlocks(Z_d, Z_m, F_d, F_m, VA, X)
    return _balance_mip_at_once(blocks, CrossEntropy(), "entropy", max_iter, tol)


# =============================================================================
# Legacy function (deprecated, kept for backward compatibility)
# =============================================================================


class MIPBalanceResultLegacy(BaseModel):
    """Result payload for complete MIP balancing (legacy format)."""

    matrix: pd.DataFrame
    row_balance_max_diff: float
    col_balance_max_diff: float
    pib_production: float
    pib_expenditure: float
    pib_diff: float
    iterations: int
    converged: bool

    model_config = ConfigDict(arbitrary_types_allowed=True)


def balance_complete_mip(
    mip_df: pd.DataFrame,
    *,
    n_products: int,
    n_sectors: int,
    va_row_indices: list[int],
    import_row_indices: list[int],
    fd_col_indices: list[int],
    fix_va: bool = True,
    max_iterations: int = 1000,
    tolerance: float = 1e-4,
) -> MIPBalanceResultLegacy:
    """Balance a complete MIP using GRAS method (legacy interface).

    DEPRECATED: Use balance_mip_gras() for new code.

    This function balances the entire MIP system to satisfy:
    1. Row balance (supply = demand for each product)
    2. Column balance (inputs = production for each sector)
    3. PIB identity (production = expenditure)

    Note: Due to mathematical constraints, perfect supply-demand balance
    is not achievable when imported final demand > 0.

    Args:
        mip_df: Full MIP DataFrame
        n_products: Number of product rows (first n rows)
        n_sectors: Number of sector columns (first n columns)
        va_row_indices: Indices of VA rows
        import_row_indices: Indices of import rows
        fd_col_indices: Indices of final demand columns
        fix_va: If True, preserve VA values
        max_iterations: Maximum GRAS iterations
        tolerance: Convergence tolerance

    Returns:
        MIPBalanceResultLegacy with balanced matrix and diagnostics
    """
    M = mip_df.to_numpy(copy=True, dtype=float)

    # Extract blocks
    Z_d = M[:n_products, :n_sectors]
    Z_m = (
        M[import_row_indices, :n_sectors]
        if import_row_indices
        else np.zeros((n_products, n_sectors))
    )
    F_d = M[:n_products, fd_col_indices]
    F_m = (
        M[import_row_indices, fd_col_indices]
        if import_row_indices
        else np.zeros((n_products, len(fd_col_indices)))
    )
    VA = M[va_row_indices, :n_sectors]
    X = Z_d.sum(axis=0) + VA.sum(axis=0)

    if fix_va:
        VA_original = VA.copy()

    # Balance using GRAS
    result = balance_mip_gras(
        Z_d,
        Z_m,
        F_d,
        F_m,
        VA,
        X,
        max_iter=max_iterations,
        tol=tolerance,
    )

    # Restore VA if fixed
    if fix_va:
        result.VA[:] = VA_original

    # Write back to matrix
    M[:n_products, :n_sectors] = result.Z_d
    M[:n_products, fd_col_indices] = result.F_d
    if import_row_indices:
        M[import_row_indices, :n_sectors] = result.Z_m
        M[import_row_indices, fd_col_indices] = result.F_m
    M[va_row_indices, :n_sectors] = result.VA

    # Calculate PIB
    pib_production = float(result.VA.sum())
    pib_expenditure = float(result.F_d.sum() - result.F_m.sum())

    return MIPBalanceResultLegacy(
        matrix=pd.DataFrame(M, index=mip_df.index, columns=mip_df.columns),
        row_balance_max_diff=result.error_product,
        col_balance_max_diff=result.error_industry,
        pib_production=pib_production,
        pib_expenditure=pib_expenditure,
        pib_diff=abs(pib_production - pib_expenditure),
        iterations=result.iterations,
        converged=result.converged,
    )

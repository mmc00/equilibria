"""The decomposition path factors on the shock solve's MUMPS analysis.

The shock's bordered Newton system (``RatioBorder``) and the path's bordered sub-step
system have the same pattern (measured on 20x41: 210,135 rows, 1,314,549 nonzeros, the
same MUMPS settings), so the path keeps the shock's symbolic analysis (~2 s on 20x41)
instead of computing it again.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from equilibria.family.altertax.shocks import load_tms_shock
from tests.family._prep import _newton_mumps
from tests.family.test_altertax_decomp_path import DATA, folder


def _matrix(n: int, seed: int) -> sp.csr_matrix:
    """A nonsingular sparse matrix with a fixed pattern and ``seed``-dependent values."""
    rng = np.random.default_rng(seed)
    base = sp.random(n, n, density=0.1, random_state=np.random.default_rng(0)).tocsr()
    base.data = rng.uniform(0.5, 1.5, base.nnz)
    return (base + sp.diags(np.full(n, float(n)))).tocsr()


def test_linear_factors_on_the_kept_analysis(monkeypatch):
    """Given a kept analysis of the same pattern and settings, ``_Linear`` factors on it
    (no new MUMPS instance) and its solves are exact."""
    pytest.importorskip("mumps")
    from pyomo.contrib.pynumero.linalg import mumps_interface as mi

    from equilibria.family.altertax.path import _Linear
    from equilibria.family.period_newton import ICNTL6_FAMILY
    from equilibria.solver.newton_tr import _mumps_pattern

    monkeypatch.setenv("EQUILIBRIA_GTAP_TR_LINSOLVE", "mumps")
    a, b = _matrix(60, 1), _matrix(60, 2)
    first = _Linear()
    first.factor(a)
    keep = {"sig": _mumps_pattern(a, ICNTL6_FAMILY, True), "lu": first.lu}

    def no_new_instance(*args, **kwargs):
        raise AssertionError("a new MUMPS analysis despite the kept one")

    monkeypatch.setattr(mi, "MumpsCentralizedAssembledLinearSolver", no_new_instance)
    lin = _Linear(keep)
    lin.factor(b)
    assert lin.lu is keep["lu"]
    rhs = np.arange(60, dtype=float)
    np.testing.assert_allclose(b @ lin.solve(rhs), rhs, rtol=0, atol=1e-10)


def test_linear_analyses_when_the_kept_pattern_differs(monkeypatch):
    """A kept analysis of another pattern is not used."""
    pytest.importorskip("mumps")
    from equilibria.family.altertax.path import _Linear
    from equilibria.family.period_newton import ICNTL6_FAMILY
    from equilibria.solver.newton_tr import _mumps_pattern

    monkeypatch.setenv("EQUILIBRIA_GTAP_TR_LINSOLVE", "mumps")
    other = _matrix(61, 1)
    first = _Linear()
    first.factor(other)
    keep = {"sig": _mumps_pattern(other, ICNTL6_FAMILY, True), "lu": first.lu}
    lin = _Linear(keep)
    b = _matrix(60, 2)
    lin.factor(b)
    assert lin.lu is not keep["lu"]
    rhs = np.ones(60)
    np.testing.assert_allclose(b @ lin.solve(rhs), rhs, rtol=0, atol=1e-10)


@pytest.fixture(scope="module")
def mumps_run(tmp_path_factory):
    pytest.importorskip("pyomo")
    pytest.importorskip("mumps")
    from equilibria.family.altertax.run import solve_altertax

    mp = pytest.MonkeyPatch()
    for k, v in {**_newton_mumps(), "EQUILIBRIA_GTAP_TR_LINSOLVE": "mumps"}.items():
        mp.setenv(k, v)
    mp.setenv("EQUILIBRIA_FAMILY_CACHE", str(tmp_path_factory.mktemp("cache")))
    ds = "gtap7_3x3"
    try:
        yield solve_altertax(
            DATA / ds,
            prm=folder(ds) / "parameters.prm",
            shock=load_tms_shock(folder(ds) / "tms_rate10.shk"),
            trade_balance="ratio",
            cache_root=tmp_path_factory.mktemp("c_3x3"),
            decomp_steps=2,
        )
    finally:
        mp.undo()


def test_path_does_no_mumps_analysis_of_its_own(mumps_run):
    """Under the ratio closure the path's bordered sub-steps factor on the shock
    solve's analysis: no ``mumps_symbolic`` phase in the path."""
    path = mumps_run.decomp_path
    assert path.steps == 2 and path.substep == "newton"
    assert "mumps_numeric" in path.phases
    assert "mumps_symbolic" not in path.phases


def test_the_kept_analysis_is_freed_after_the_path(mumps_run):
    """The run's MUMPS analysis is dropped once the path no longer needs it."""
    assert mumps_run.result.session.run.mumps == {}

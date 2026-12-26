"""The pivot order by region: same solution as MUMPS's default order, less to factor."""

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("jax")
pytest.importorskip("mumps")

from tests.family._data import load_params  # noqa: E402


def _run(monkeypatch, min_unknowns):
    from equilibria.family import mumps_order
    from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static, shock

    monkeypatch.setenv("EQUILIBRIA_GTAP_TR_LINSOLVE", "mumps")
    monkeypatch.setattr(mumps_order, "MIN_UNKNOWNS", min_unknowns)
    fits = []
    original = mumps_order.MumpsOrder.fit

    def fit(self, J, analyse):
        fits.append((original(self, J, analyse), self.joint, J.shape[0]))
        return fits[-1][0]

    monkeypatch.setattr(mumps_order.MumpsOrder, "fit", fit)
    # the chain's share of a small model is above the limit of a large one
    monkeypatch.setattr(mumps_order, "MAX_JOINT", 2)
    p = load_params("gtap7_10x7")
    cfg = ClosureConfig.gtap_default()
    ex = Exercise(
        GTAP(p, cfg, residual_region=list(p.sets.r)[-1], backend="family"),
        gtap_static("gtap", solve_check=True),
        shock=shock({"tm": {(i, d): 10.0 for i in p.sets.i for d in p.sets.r}}, p, cfg),
    )
    codes = ex.run()
    assert {codes[k]["code"] for k in ("check", "shock")} == {"optimal"}
    model: Any = ex.model
    return fits, {n: v.value.copy() for n, v in model.mp.vars.items()}


def test_the_order_by_region_gives_the_same_solution(monkeypatch):
    fits, want = _run(monkeypatch, 10**9)
    assert fits == []  # small: MUMPS's default order
    fits, got = _run(monkeypatch, 1)
    assert fits and all(ok for ok, *_ in fits)
    n_reg, n_com = 10, 7
    for _, joint, n in fits:
        # a price and a quantity per good and exporter, plus a few totals per region
        assert 2 * n_reg * n_com * 0.8 < joint < 2 * n_reg * n_com + 8 * n_reg < n / 20
    for name, x in want.items():
        np.testing.assert_allclose(got[name], x, rtol=1e-6, atol=1e-7, err_msg=name)


def test_every_factorization_has_the_pattern_analysed(monkeypatch, capfd):
    """With GMIN set, a young factorization is redone at each step: those matrices need
    the chain too (without it MUMPS refused them and the 20x41 shock did not converge)."""
    monkeypatch.setenv("EQUILIBRIA_GTAP_GMIN", "1e-8")
    monkeypatch.setenv("EQUILIBRIA_GTAP_TR_JAC_REFRESH", "5")
    fits, _ = _run(monkeypatch, 1)
    assert fits and all(ok for ok, *_ in fits)
    err = capfd.readouterr().err
    assert "numeric factorization done" in err
    assert "MUMPS FAILED" not in err


def _mumps_free_analyse(m, icntl6, icntl7):
    n = m.shape[0]
    return np.arange(1, n + 1), np.arange(1, n + 1)


def _two_regions():
    # cells 0-2 of region 0, 3-5 of region 1, 6 a world price both read; 1 and 4 are
    # bilateral flows feeding the imports 2 and 5
    J = sp.lil_matrix(np.eye(7))
    for a, b in ((0, 2), (3, 5), (2, 1), (5, 4), (1, 6), (4, 6)):
        J[a, b] = 1.0
    reg = np.array([0, 0, 0, 1, 1, 1, -1])
    two = np.array([0, 1, 0, 0, 1, 0, 0], dtype=bool)
    return J.tocsr(), (reg, two)


def test_layers_and_chain(monkeypatch):
    from equilibria.family.mumps_order import MumpsOrder

    J, cells = _two_regions()
    order = MumpsOrder(cells, cells)
    import equilibria.family.mumps_order as mod

    monkeypatch.setattr(mod, "MAX_JOINT", 1)
    assert order.fit(J, _mumps_free_analyse)
    # inside (0, 1, 3, 4), then the imports (2, 5), then the world price
    np.testing.assert_array_equal(order.perm, [1, 2, 5, 3, 4, 6, 7])
    linked = order.link(J)
    assert linked.nnz == J.nnz + 1  # imports of region 0 to those of region 1
    assert (linked != J).nnz == 0  # a stored zero: same matrix


def test_a_system_with_no_such_structure_keeps_the_default():
    from equilibria.family.mumps_order import MumpsOrder

    J = sp.csr_matrix(np.ones((6, 6)))
    cells = (np.arange(6), np.zeros(6, dtype=bool))
    assert not MumpsOrder(cells, cells).fit(J, _mumps_free_analyse)


def test_the_order_is_kept_for_the_same_pattern(monkeypatch):
    import equilibria.family.mumps_order as mod

    J, cells = _two_regions()
    calls, store = [], {}

    def analyse(*a):
        calls.append(a)
        return _mumps_free_analyse(*a)

    monkeypatch.setattr(mod, "MAX_JOINT", 1)
    assert mod.MumpsOrder(cells, cells, store).fit(J, analyse)
    n = len(calls)
    other = J.copy()
    other.data *= 2.0
    assert mod.MumpsOrder(cells, cells, store).fit(other, analyse)
    assert len(calls) == n
    other.data[other.indptr[0]] = 0.0  # a pivot is zero now: found again
    with pytest.raises(AssertionError):
        assert mod.MumpsOrder(cells, cells, store).fit(other, analyse)
    assert len(calls) > n

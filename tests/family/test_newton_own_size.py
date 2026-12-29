"""A cell of a few dollars is held to its own size, not to the solver's absolute
tolerance (MAR-370): a wrong value of it is solved further, or the period fails."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from equilibria.family import period_newton as pn
from equilibria.family.mp_arrays import Squared

DOLLARS = 6e-12  # an export of 6 dollars, in the model's units


class Tiny:
    """``p = 1.1`` and a demand ``q = DOLLARS * p**-34``, as gas in GTAP 10A."""

    x0 = np.array([1.0, DOLLARS])
    solution = np.array([1.1, DOLLARS * 1.1**-34])

    def F(self, z: Any) -> np.ndarray:
        return np.array([z[0] - 1.1, z[1] - DOLLARS * z[0] ** -34])

    def J(self, z: Any) -> Any:
        return sp.csr_matrix([[1.0, 0.0], [34 * DOLLARS * z[0] ** -35, 1.0]])


FREE = (0.0, False, -np.inf, np.inf)
SQ = Squared(["eq_p", "eq_q"], ["p", "q"], {"p": FREE, "q": FREE})


def _first_solve_stops_at(monkeypatch: Any, point: np.ndarray, fail_next: bool = False):
    """The first Newton of ``_newton`` returns ``point`` as solved; the next are real."""
    import types

    import equilibria.solver.newton_tr as ntr

    real, calls = ntr.newton_tr, []

    def fake(*a: Any, **k: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            return types.SimpleNamespace(success=True, x=point.copy(), nit=3, step=None)
        if fail_next:
            return types.SimpleNamespace(
                success=False, x=np.asarray(a[2]), nit=300, step=None
            )
        return real(*a, **k)

    monkeypatch.setattr(ntr, "newton_tr", fake)
    return calls


@pytest.fixture(autouse=True)
def _direct(monkeypatch):
    monkeypatch.setenv("EQUILIBRIA_GTAP_TR_LINSOLVE", "direct")


def test_the_absolute_residual_does_not_see_a_negative_export():
    wrong = np.array([1.1, -7 * DOLLARS])
    assert np.abs(Tiny().F(wrong)).max() < pn.CODE_RESIDUAL
    col, row = pn.own_size_scales(Tiny().J(Tiny.x0), Tiny.x0)
    assert col == pytest.approx([1.0, DOLLARS])
    assert np.abs(row * Tiny().F(wrong)).max() > 0.1


def test_a_wrong_tiny_cell_is_solved_further(monkeypatch):
    calls = _first_solve_stops_at(monkeypatch, np.array([1.1, -7 * DOLLARS]))
    res, resid, code = pn._newton(Tiny(), SQ)
    assert code == 1 and len(calls) == 2
    assert res.x == pytest.approx(Tiny.solution, rel=1e-5, abs=0)
    assert resid < pn.CODE_RESIDUAL and res.nit >= 3


def test_a_wrong_tiny_cell_that_stays_wrong_is_not_solved(monkeypatch, caplog):
    _first_solve_stops_at(monkeypatch, np.array([1.1, -7 * DOLLARS]), fail_next=True)
    with caplog.at_level(logging.WARNING, logger=pn.__name__):
        assert pn._newton(Tiny(), SQ)[2] == 2
    assert "eq_q" in caplog.text and "of its own size" in caplog.text


def test_a_right_point_is_left_as_it_is(monkeypatch):
    calls = _first_solve_stops_at(monkeypatch, Tiny.solution)
    res, _, code = pn._newton(Tiny(), SQ)
    assert code == 1 and len(calls) == 1
    assert (res.x == Tiny.solution).all()

"""``newton_tr(stall=...)`` stops a solve that no longer gets closer (MAR-370)."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from equilibria.solver.newton_tr import newton_tr

BIG = np.full(2, 1e20)


def _past_the_turn(z: Any) -> np.ndarray:
    """``x**2 + 1e-2 = 0`` has no solution: |F| cannot go below 1e-2."""
    return np.array([z[0] ** 2 + 1e-2, z[1] - 2.0])


def _j(z: Any) -> Any:
    return sp.csr_matrix(np.array([[2 * z[0] + 1e-300, 0.0], [0.0, 1.0]]))


def _solve(f: Any, x0: list[float], **k: Any) -> Any:
    return newton_tr(f, _j, np.array(x0), -BIG, BIG, linsolve="direct", **k)


def test_a_solve_that_no_longer_gets_closer_stops():
    res = _solve(_past_the_turn, [1.0, 0.0], stall=20)
    assert res.stalled and not res.success
    assert 20 < res.nit < 60


def test_without_stall_it_goes_on_to_maxit():
    res = _solve(_past_the_turn, [1.0, 0.0], maxit=90)
    assert not res.stalled and not res.success and res.nit == 90


def test_the_last_step_points_at_the_unknown_that_cannot_settle():
    step = _solve(_past_the_turn, [1.0, 0.0], stall=20).step
    assert abs(step[0]) > 1e3 * abs(step[1])


def test_a_solve_that_converges_is_the_same_with_stall():
    def f(z: Any) -> np.ndarray:
        return np.array([z[0] ** 2 - 4.0, z[1] - 2.0])

    plain, watched = (_solve(f, [30.0, 0.0], stall=s) for s in (None, 60))
    assert watched.success and not watched.stalled
    assert plain.nit == watched.nit and np.array_equal(plain.x, watched.x)

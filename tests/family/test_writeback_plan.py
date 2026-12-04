"""``post_solve._writeback_plan`` from the squared ids equals the plan from the names."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.family.test_pairing_cache import _square, route  # noqa: E402,F401


def _plans_equal(a, b):
    assert [c for c, *_ in a] == [c for c, *_ in b]
    for (ca, va, cols_a, pos_a), (_cb, vb, cols_b, pos_b) in zip(a, b, strict=True):
        assert va is vb, ca
        assert np.array_equal(cols_a, cols_b), ca
        assert np.array_equal(pos_a, pos_b), ca


def test_plan_from_ids_is_the_plan_from_names(route, monkeypatch):  # noqa: F811
    from equilibria.family import post_solve
    from equilibria.family.mp_arrays import Squared

    mp = route[6]
    sq = _square(route)
    assert sq.ids is not None
    by_names = Squared(sq.row_names, sq.col_names, {})
    want = post_solve._writeback_plan(mp, by_names)

    def no_names(*a, **k):
        raise AssertionError("the plan split the column names")

    monkeypatch.setattr(post_solve, "_split", no_names)
    _plans_equal(post_solve._writeback_plan(mp, sq), want)

"""``MPArrays.build`` seeds ``_flat_index`` for the cross-period variables whose keys
are the product of their sets and the periods: the seeded positions are the ones
``_flat_index`` computes from the keys."""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.family.test_squared_system import _backends  # noqa: E402


def test_seeded_positions_are_the_computed_ones():
    from equilibria.family.mp_arrays import MPArrays
    from equilibria.family.squared_system import _flat_index

    p, backend, state, cross = _backends("gtap7_3x3")
    mp = MPArrays.build(state, backend, cross, params=p)
    seeded = 0
    for v, doms in cross.var_domains.items():
        var = mp.vars[v]
        fresh = copy.copy(var)
        fresh.__dict__ = {k: x for k, x in var.__dict__.items() if k != "_dense_flat"}
        want = _flat_index(fresh, doms, cross.sets)
        key = (doms, tuple(tuple(cross.sets[d]) for d in doms))
        hit = var.__dict__.get("_dense_flat", {}).get(key)
        if hit is not None:
            seeded += 1
            assert np.array_equal(hit, want), v
    # every variable but the mq_* aggregates (their keys are not a product)
    assert seeded == sum(1 for v in cross.var_domains if not v.startswith("mq_"))

"""The packed records rebuild the recorded trees, and give the same leaves and terms."""

import pickle

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.family._data import load_params  # noqa: E402
from tests.family._oracle import comp_stat_closure  # noqa: E402


def _tree(x):
    from equilibria.family.recorder import Node

    if not isinstance(x, Node):
        return float(x)
    if x.op == "v":
        name, flat, level, scalar = x.args
        return ("v", name, int(flat), repr(float(level)), bool(scalar))
    return (x.op, *(_tree(c) for c in x.children()))


@pytest.fixture(scope="module", params=["gtap7_3x3", "gtap7_10x7"])
def recorded(request):
    """``(trees as recorded, the backend that packed them)`` of one recording."""
    from equilibria.backends import family_backend as fb
    from equilibria.templates.gtap.gtap_block_model import compose_block_state

    p = load_params(request.param)
    model, state = compose_block_state(
        p, p.sets, comp_stat_closure(True), list(p.sets.r)[-1]
    )
    trees = {}
    original = fb.FamilyBackend._packed

    def keep(self, name, cells):
        trees[name] = list(cells)
        return original(self, name, cells)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fb.FamilyBackend, "_packed", keep)
        b = fb.FamilyBackend()
        b.build(model, skip=state.ifsub_skipped)
    return trees, b


def test_every_row_is_rebuilt_as_recorded(recorded):
    trees, b = recorded
    assert list(trees) == list(b.records)
    for name, cells in trees.items():
        packed = b.records[name]
        assert len(packed) == len(cells)
        for (idx, want), (idx2, got) in zip(cells, packed, strict=True):
            assert idx == idx2
            assert _tree(got.lhs) == _tree(want.lhs)
            assert _tree(got.rhs) == _tree(want.rhs)


def test_row_leaves_are_those_of_the_trees(recorded):
    from equilibria.family.fscale import RowLeaves, row_leaves

    trees, b = recorded
    leaves = b.row_leaves()
    walked = RowLeaves(trees)
    assert leaves.fam_off == walked.fam_off
    assert np.array_equal(leaves.indptr, walked.indptr)
    k = 0
    for cells in trees.values():
        for _, res in cells:
            assert leaves.leaves(k) == row_leaves(res)
            k += 1


def test_terms_are_those_of_the_trees(recorded):
    from equilibria.family.recorder import residual_terms

    trees, b = recorded
    for name, cells in trees.items():
        table = b._term_table(name, b.records[name])
        names = list(table.vars)
        got = {
            int(b_.t[i]): b_.term(i, names)
            for b_ in table.buckets
            for i in range(len(b_.rows))
        }
        want = [t for _, res in cells for _, t in residual_terms(res)]
        assert len(got) == len(want)
        for t, term in enumerate(want):
            w, g = _tree(term), _tree(got[t])

            def bare(x):  # a rebuilt term has no level, folding does not read it
                if isinstance(x, tuple) and x[0] == "v":
                    return x[:3]
                return tuple(map(bare, x)) if isinstance(x, tuple) else x

            assert bare(g) == bare(w)


def test_pickle_round_trip(recorded):
    _, b = recorded
    name = max(b.records, key=lambda n: len(b.records[n]))
    again = pickle.loads(pickle.dumps(b.records[name]))
    k = len(again) // 2
    assert again[k][0] == b.records[name][k][0]
    assert _tree(again[k][1].rhs) == _tree(b.records[name][k][1].rhs)

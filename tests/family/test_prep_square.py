"""Closure, squaring and matching on arrays give the system Pyomo hands to the solver.

Oracle: photo B, the squared system right before PyomoNLP is built (active rows, free
columns in paired order, every cell of the active period). The input is the core's
prepare of photo A's period (``core_prep``), so the core and the squaring are checked
end to end.
"""

from __future__ import annotations

import pytest

from tests.family._core import core_prep
from tests.family._prep import capture_dir, core_template
from tests.family.test_sp_arrays import _closure, _params


class _DS(str):
    """A dataset name that also carries the ifSUB of the case."""

    ifsub: int = 1


def _ds(name: str, ifsub: int = 1) -> _DS:
    d = _DS(name)
    d.ifsub = ifsub
    return d


# ifSUB=0 only on 3x3, where it accepts the instruments that ifSUB=1 rejects.
DATASETS = (
    _ds("gtap7_3x3"),
    _ds("gtap7_10x7"),
    pytest.param(_ds("gtap7_15x10"), marks=pytest.mark.slow),
    _ds("gtap7_3x3", 0),
)


def _ids(ds) -> str:
    return str(ds) if ds.ifsub == 1 else f"{ds}-ifsub{ds.ifsub}"


def _closure_of(ds):
    """The driver's ``base_closure`` at the ifSUB of the case."""
    c = _closure()
    return c if getattr(ds, "ifsub", 1) == 1 else c.model_copy(update={"if_sub": False})


@pytest.fixture(scope="module", params=DATASETS, ids=_ids)
def case(request):
    from equilibria.family.prep_capture import pairs
    from equilibria.family.sp_arrays import sp_reference_arrays

    ds = request.param
    p = _params(ds)
    ref = sp_reference_arrays(p, _closure_of(ds), list(p.sets.r)[-1])
    calls = pairs(capture_dir(ds, ifsub=ds.ifsub))
    return ds, p, ref, calls, _masks(p, calls)


def _masks(p, calls):
    """Built once per dataset and reused by every call (keyed by component)."""
    from equilibria.family.mp_arrays import MPArrays
    from equilibria.family.prep_square import ConditionalMasks

    return ConditionalMasks.from_params(p, MPArrays.from_photo(calls[0][0]))


def _recipe(a, p, ref, ds):
    """Photo A's period prepared by the core's steps (``p``, ``ref``: the case's,
    the core reads its own)."""
    from equilibria.family.mp_arrays import MPArrays

    built = core_template(str(ds), ifsub=getattr(ds, "ifsub", 1))
    return core_prep(built, MPArrays.from_photo(a), a.period)


def _square(mp, a, p, b, ref, masks, ds):
    from equilibria.family.prep_square import square

    inc = {r: list(c) for r, c in zip(b.con_names, b.incidence, strict=True)}
    return square(
        mp,
        a.period,
        params=p,
        closure=_closure_of(ds),
        incidence=inc,
        exogenous=ref.exogenous,
        masks=masks,
    )


def _hard(b):
    return {(e, v) for e, v, h in b.forced if h}


@pytest.mark.parametrize("k", range(3))
def test_square_matches_pyomo(case, k):
    from equilibria.family.mp_arrays import compare, squared_from_photo

    ds, p, ref, calls, masks = case
    if k >= len(calls):
        pytest.skip("fewer solve calls")
    a, b = calls[k]
    got = _square(_recipe(a, p, ref, ds), a, p, b, ref, masks, ds)
    inc = {r: set(c) for r, c in zip(b.con_names, b.incidence, strict=True)}
    assert compare(got, squared_from_photo(b), inc, _hard(b)) == []


def test_hard_pairs_kept(case):
    ds, p, ref, calls, masks = case
    for a, b in calls:
        got = _square(_recipe(a, p, ref, ds), a, p, b, ref, masks, ds)
        pairs = set(zip(got.row_names, got.col_names, strict=True))
        assert _hard(b)
        assert _hard(b) <= pairs


def test_gams_pairs_equal_pyomo(case):
    """The (eq, var, hard) pairs handed to the matching are the ones Pyomo built."""
    from equilibria.family.prep_square import gams_pairs

    ds, p, ref, calls, masks = case
    for a, b in calls:
        got = gams_pairs(_recipe(a, p, ref, ds), params=p, mode="gtap")
        assert set(got) == set(b.forced)


def test_overdetermined_raises(case):
    """One free column fewer than rows: Pyomo would drop an equation by matching."""
    ds, p, ref, calls, masks = case
    a, b = calls[-1]
    mp = _recipe(a, p, ref, ds)
    sq = _square(mp, a, p, b, ref, masks, ds)
    name = next(c for c in sq.col_names if c.startswith("xp["))
    comp, key = name[:-1].split("[")
    v = mp.vars[comp]
    v.fixed[v.pos(tuple(key.split(",")))] = True
    with pytest.raises(ValueError, match="over-determined"):
        _square(mp, a, p, b, ref, masks, ds)


def test_gap_raises(case):
    """More free columns than rows: Pyomo would fix variables by matching."""
    ds, p, ref, calls, masks = case
    a, b = calls[-1]
    mp = _recipe(a, p, ref, ds)
    r = (
        mp.rows["eq_xp"]
        if "eq_xp" in mp.rows
        else next(r for r in mp.rows.values() if r.active.any())
    )
    r.active[int(r.active.nonzero()[0][0])] = False
    with pytest.raises(ValueError, match="gap"):
        _square(mp, a, p, b, ref, masks, ds)


def test_missing_component_raises(case):
    ds, p, ref, calls, masks = case
    a, b = calls[-1]
    mp = _recipe(a, p, ref, ds)
    del mp.vars["pmt"]
    with pytest.raises(KeyError, match="pmt"):
        _square(mp, a, p, b, ref, masks, ds)


def test_input_not_mutated(case):
    import numpy as np

    ds, p, ref, calls, masks = case
    a, b = calls[-1]
    mp = _recipe(a, p, ref, ds)
    before = {n: (v.fixed.copy(), v.lb.copy()) for n, v in mp.vars.items()}
    _square(mp, a, p, b, ref, masks, ds)
    for n, (f, lb) in before.items():
        np.testing.assert_array_equal(mp.vars[n].fixed, f)
        np.testing.assert_array_equal(mp.vars[n].lb, lb)


def test_exogenous_is_required(case):
    """The registered instruments come from the model (``SPRef.exogenous``)."""
    from equilibria.family.prep_square import square

    ds, p, ref, calls, masks = case
    a, b = calls[-1]
    inc = {r: list(c) for r, c in zip(b.con_names, b.incidence, strict=True)}
    with pytest.raises(TypeError):
        square(  # ty: ignore[no-matching-overload]
            _recipe(a, p, ref, ds),
            a.period,
            params=p,
            closure=_closure_of(ds),
            incidence=inc,
            masks=masks,
        )


def test_masks_required(case):
    """The data masks are built once per run: ``masks`` has no default."""
    from equilibria.family.prep_square import square

    ds, p, ref, calls, _ = case
    a, b = calls[-1]
    inc = {r: list(c) for r, c in zip(b.con_names, b.incidence, strict=True)}
    with pytest.raises(TypeError):
        square(  # ty: ignore[no-matching-overload]
            _recipe(a, p, ref, ds),
            a.period,
            params=p,
            closure=_closure_of(ds),
            incidence=inc,
            exogenous=ref.exogenous,
        )


def test_masks_reject_other_keys(case):
    """Masks built for one key layout raise on a permuted or a different-size mp."""
    import copy

    _, _, _, calls, masks = case
    mp = _mp_of(calls)
    masks.get(mp, "xp")  # same keys: fine (equal list, other object too)
    assert masks.get(mp.copy(), "xp") is masks.outside["xp"]
    permuted = copy.copy(mp)
    permuted.vars = dict(mp.vars)
    v = copy.copy(mp.vars["xp"])
    v.keys = list(reversed(v.keys))
    permuted.vars["xp"] = v
    assert v.keys != masks._keys["xp"]
    with pytest.raises(ValueError, match="other keys"):
        masks.get(permuted, "xp")
    short = copy.copy(mp)
    short.vars = dict(mp.vars)
    w = copy.copy(mp.vars["xp"])
    w.keys = w.keys[:-1]
    short.vars["xp"] = w
    with pytest.raises(ValueError, match="other keys"):
        masks.get(short, "xp")


def _mp_of(calls):
    from equilibria.family.mp_arrays import MPArrays

    return MPArrays.from_photo(calls[0][0])


def _pairs_differing(got, b):
    """Rows of ``got`` whose column is not the one Pyomo paired (photo B's pairs)."""
    assert sorted(got.row_names) == sorted(b.con_names)
    want = dict(zip(b.con_names, b.var_names, strict=True))
    return [
        r for r, c in zip(got.row_names, got.col_names, strict=True) if want[r] != c
    ]


def test_pairs_equal_pyomo_with_b_incidence(case):
    """Same rows, same columns, same pairs as Pyomo's ``structural_matching``."""
    ds, p, ref, calls, masks = case
    for a, b in calls:
        got = _square(_recipe(a, p, ref, ds), a, p, b, ref, masks, ds)
        assert _pairs_differing(got, b) == []


def test_pairing_must_be_a_permutation():
    from equilibria.family.prep_square import _check_permutation
    from equilibria.solver._matching import match_rows

    rnames, cnames = ["r0", "r1", "r2"], ["c0", "c1", "c2"]
    adjacency = [[0, 1], [1, 2], [2]]
    # Two active forced pairs on the same column: the later overwrites pair_right, so
    # both rows end up paired with c1.
    pairs = [(0, 1, False), (1, 1, False)]
    paired = match_rows(3, adjacency, pairs)
    assert len(set(paired)) < 3
    with pytest.raises(ValueError, match=r"r0.*r1.*c1|c1.*r0.*r1"):
        _check_permutation(paired, rnames, cnames, pairs)

    ok = match_rows(3, adjacency, [(0, 0, False)])
    _check_permutation(ok, rnames, cnames, [(0, 0, False)])

    with pytest.raises(ValueError, match="r2"):
        _check_permutation([0, 1, -1], rnames, cnames, [])


def test_xf_mask_follows_xfflag_on_tiny_factor_cells(case):
    """A factor cell with 0 < EVFB <= 1e-12 has no eq_pfaeq / eq_pfyeq (xfflag is 0),
    so its xf, pf, pfa and pfy must be fixed too: a mask of ``vfm > 0`` left them free
    with no row, an MCP gap on CEPAL's 50x40 GTAP 12 base (Laos, MAR-331)."""
    import copy

    from equilibria.blocks.gtap._derived_params import xfflag_data
    from equilibria.family.prep_square import ConditionalMasks

    _, p, _, calls, _ = case
    p = copy.deepcopy(p)
    bm = p.benchmark
    cell = next(k for k, v in bm.vfm.items() if v and float(v) > 1e-6)
    for table in (bm.vfm, bm.evfb):
        table[cell] = 1e-15
    assert xfflag_data(p, p.sets)[cell] == 0.0
    mp = _mp_of(calls)
    masks = ConditionalMasks.from_params(p, mp)
    for name in ConditionalMasks.OUTSIDE_XF:
        v = mp.var(name)
        hits = [i for i, k in enumerate(v.keys) if tuple(k[:3]) == cell]
        assert hits, name
        assert masks.outside[name][hits].all(), name


def test_inactive_activity_masks_its_prices(case):
    """An activity with no output (xFlag 0, here one whose make flow is removed) has no
    eq for pnd / pva, and when it was the only maker of its commodity in the region,
    none for ps (xsFlag 0) nor, with no exports, for pet (xetFlag 0). GAMS fixes the four
    with their quantities (model.gms: pnd / pva by ndFlag / vaFlag, ps by xsFlag, pet
    by xetFlag); an unmasked one is an MCP gap (Uruguay's 26-dollar gas in a 40x41
    GTAP 10A base, MAR-370)."""
    import copy

    from equilibria.family.prep_square import ConditionalMasks

    _, p, _, calls, _ = case
    p = copy.deepcopy(p)
    bm = p.benchmark
    r, a, i = next(k for k, v in bm.makb.items() if v and float(v) > 1e-6)
    for k in [k for k in bm.makb if k[0] == r and (k[1] == a or k[2] == i)]:
        bm.makb[k] = 0.0
    for k in [k for k in bm.vxsb if k[0] == r and k[1] == i]:
        bm.vxsb[k] = 0.0
    mp = _mp_of(calls)
    masks = ConditionalMasks.from_params(p, mp)
    for name, cell in (
        ("pnd", (r, a)),
        ("pva", (r, a)),
        ("ps", (r, i)),
        ("pet", (r, i)),
    ):
        v = mp.var(name)
        hits = [j for j, k in enumerate(v.keys) if tuple(k[:2]) == cell]
        assert hits, name
        assert masks.outside[name][hits].all(), name


def test_activity_price_masks_empty_on_full_data(case):
    """On the shipped bases every activity produces and exports, so the new masks fix
    nothing: the change only acts on near-empty activities (MAR-370)."""
    _, _, _, _, masks = case
    for name in ("pnd", "pva", "ps", "pet"):
        assert not masks.outside[name].any(), name


def test_fixed_factor_demand_takes_the_factor_price(case):
    """``xf`` fixed and no ``eq_pfeq`` row: ``eq_xfeq`` goes with ``pf``, so that
    ``eq_pvaeq`` keeps ``pva`` (MAR-371)."""
    ds, p, ref, calls, masks = case
    a, b = calls[-1]
    got = _square(_recipe(a, p, ref, ds), a, p, b, ref, masks, ds)
    pairs = dict(zip(got.row_names, got.col_names, strict=True))
    pva = {r: c for r, c in pairs.items() if r.startswith("eq_pvaeq[")}
    assert pva
    assert {r: c for r, c in pva.items() if c != r.replace("eq_pvaeq", "pva")} == {}
    natres = {
        r: c for r, c in pairs.items() if r.startswith("eq_xfeq[") and "NatRes" in r
    }
    assert natres
    assert {r: c for r, c in natres.items() if c != r.replace("eq_xfeq", "pf")} == {}

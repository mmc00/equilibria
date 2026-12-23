"""A fixed factor's demand row is paired with its price, as in GAMS (MAR-371).

GAMS keeps ``xf`` free and pairs ``xfeq.xf`` and ``pfeq.pf``. Here a sector-specific
factor has ``xf`` fixed and no ``eq_pfeq`` row, which leaves ``eq_xfeq`` and ``pf`` without
a partner. Left to the matching, ``eq_pvaeq`` was paired with ``pfa``: on 40x10 ``pfa`` of
Canada's gas resource fell to its floor and PATH accepted the row 1.095 off.
No solver here: the run stops as soon as the pairs of gtap7_3x3 are known.
"""

import pytest

from equilibria.sources import dataset_dir

DATASET = dataset_dir("gtap7_3x3")


class _Stop(BaseException):
    """Leaves the solve at the matching, past every ``except Exception``."""


@pytest.fixture(scope="module", params=[False, True], ids=["ifsub0", "ifsub1"])
def pairs(request):
    from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static, load, shock
    from equilibria.solver import _closure_patches

    real, seen = _closure_patches.structural_matching, {}

    def stop_after_matching(constraints, free_vars, **kwargs):
        paired = real(constraints, free_vars, **kwargs)
        seen.update({c.name: v.name for c, v in zip(constraints, paired, strict=True)})
        raise _Stop

    p = load(str(DATASET))
    closure = ClosureConfig.gtap_default().model_copy(update={"if_sub": request.param})
    template = GTAP(p, closure, residual_region=list(p.sets.r)[-1], backend="pyomo")
    tariffs = {(i, r): 10.0 for i in p.sets.i for r in p.sets.r}
    exercise = Exercise(
        template,
        gtap_static("gtap", solve_check=True),
        shock=shock({"tm": tariffs}, p, closure),
    )
    with pytest.MonkeyPatch.context() as mp:
        # the NLP route skips loading the PATH libraries; the matching is the same
        mp.setenv("EQUILIBRIA_GTAP_SOLVE_NLP", "1")
        mp.setattr(_closure_patches, "structural_matching", stop_after_matching)
        with pytest.raises(_Stop):
            exercise.run()
    return seen


def test_value_added_price_row_keeps_its_own_price(pairs):
    rows = {r: v for r, v in pairs.items() if r.startswith("eq_pvaeq[")}
    assert rows
    assert {r: v for r, v in rows.items() if v != r.replace("eq_pvaeq", "pva")} == {}


def test_fixed_factor_demand_is_paired_with_the_factor_price(pairs):
    rows = {
        r: v for r, v in pairs.items() if r.startswith("eq_xfeq[") and "NatRes" in r
    }
    assert rows
    assert {r: v for r, v in rows.items() if v != r.replace("eq_xfeq", "pf")} == {}

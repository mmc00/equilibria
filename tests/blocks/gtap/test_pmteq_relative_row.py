"""The import price row must reject a wrong ``pmt`` when ``esubm`` is large (MAR-371).

Written as ``pmt**(1-esubm) == sum(amw*pm**(1-esubm))``, both sides are about 1e-12 for
gas (``esubm`` 34.4) at prices around 2.2, so a solver with an absolute tolerance accepts
any ``pmt``. On 40x10 that lost 0.298 of import value, which showed up as ``walras``.
No solver here: the row is evaluated at given prices on gtap7_3x3.
"""

import pytest
from pyomo.environ import value

from equilibria.sources import dataset_dir

DATASET = dataset_dir("gtap7_3x3")
ESUBM_GAS = 34.4
PRICE = 2.2


@pytest.fixture(scope="module", params=[False, True], ids=["ifsub0", "ifsub1"])
def model(request):
    from equilibria.templates.gtap import GTAPParameters
    from equilibria.templates.gtap.gtap_block_model import build_block_single_period
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DATASET / "basedata.har",
        sets_path=DATASET / "sets.har",
        default_path=DATASET / "default.prm",
        baserate_path=DATASET / "baserate.har",
    )
    for key in p.elasticities.esubm:
        p.elasticities.esubm[key] = ESUBM_GAS
    closure = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=request.param,
        numeraire="pnum",
    )
    m = build_block_single_period(p, p.sets, closure, list(p.sets.r)[-1])
    # Bring every import price to about PRICE: pm itself, or what M_PM inlines.
    for name in ("pm", "pe", "ptmg"):
        for cell in getattr(m, name).values():
            cell.set_value(PRICE * value(cell), skip_validation=True)
    return m


def _residual(row) -> float:
    return abs(value(row.body) - value(row.upper))


def _implied_pmt(m, r, i) -> float:
    """The ``pmt`` that solves the row, from the row itself by bisection."""
    row, cell = m.eq_pmteq[r, i], m.pmt[r, i]

    def signed(x):
        cell.set_value(x, skip_validation=True)
        return value(row.body) - value(row.upper)

    lo, hi = 0.5, 10.0
    rising = signed(hi) > signed(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (signed(mid) > 0) == rising:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_a_wrong_import_price_leaves_a_large_residual(model):
    assert len(model.eq_pmteq) > 0
    for (r, i), row in model.eq_pmteq.items():
        right = _implied_pmt(model, r, i)
        assert 1.5 < right < 4.0
        model.pmt[r, i].set_value(right)
        assert _residual(row) < 1e-9
        # 7 % off, as MEX gas was on 40x10 (2.4595 against 2.2998)
        model.pmt[r, i].set_value(1.07 * right)
        assert _residual(row) > 1.0, (r, i)

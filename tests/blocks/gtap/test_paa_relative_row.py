"""The Armington price row must reject a wrong ``pa`` when the goods get dear (MAR-373).

Written as ``pa**(1-sigma) == alphad*pdp**(1-sigma) + alpham*pmp**(1-sigma)``, both sides
shrink fast with the price when ``sigma`` is large (gas, about 17), so a solver with an
absolute tolerance accepts any ``pa``. The same row as ``eq_pmteq`` (MAR-371), one level up.
No solver here: the row is evaluated at given prices on gtap7_3x3.
"""

import pytest
from pyomo.environ import value

from equilibria.sources import dataset_dir

DATASET = dataset_dir("gtap7_3x3")
ESUBD_GAS = 17.2
PRICE = 5.0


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
    for key in p.elasticities.esubd:
        p.elasticities.esubd[key] = ESUBD_GAS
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
    # Domestic and imported goods both PRICE times dearer.
    for name in ("pd", "pmt"):
        for cell in getattr(m, name).values():
            cell.set_value(PRICE * value(cell), skip_validation=True)
    return m


def _residual(row) -> float:
    return abs(value(row.body) - value(row.upper))


def _implied_pa(m, index) -> float:
    """The ``pa`` that solves the row, from the row itself by bisection."""
    row, cell = m.eq_paa[index], m.pa[index]

    def signed(x):
        cell.set_value(x, skip_validation=True)
        return value(row.body) - value(row.upper)

    lo, hi = 1.0, 25.0
    rising = signed(hi) > signed(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (signed(mid) > 0) == rising:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_a_wrong_armington_price_leaves_a_large_residual(model):
    assert len(model.eq_paa) > 0
    for index, row in model.eq_paa.items():
        right = _implied_pa(model, index)
        assert 0.8 * PRICE < right < 1.5 * PRICE, index
        model.pa[index].set_value(right)
        assert _residual(row) < 1e-9, index
        model.pa[index].set_value(1.07 * right)
        assert _residual(row) > 0.5, index

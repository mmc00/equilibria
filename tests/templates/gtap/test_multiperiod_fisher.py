"""Task 4: inter-temporal Fisher links as real Jacobian rows.

Contract: with all 3 periods seeded from the GAMS GDX, eq_rgdpmp[r,'shock']
residual must be < 1e-3 for all r.

Task 4 extension: eq_pabs, eq_pfact, eq_pwfact must ALSO be cross-period rows.
The sensitivity test detects the bug: if the constraint still uses construction-time
float constants (not live base-period Vars), perturbing base-period Vars has no
effect on the shock residual — making it insensitive when it should be sensitive.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/gtap"))

import contextlib

import pytest
from pyomo.environ import value as pv
from test_multiperiod_sets import _load_3x3_params

from equilibria.sources import find_reference

# The repo's GAMS altertax ifSUB=0 solution of this model. fbep="zero" matches the
# parameters' default factor-subsidy sign (va_subsidy_basis="gams"); MAR-326 moved
# the seed here from a machine-local GTAP 11 GDX. Measured on GTAP 10A: every
# Fisher row at shock within 6e-8 of zero at the seed (fbep="header" gives the same).
_FOLDER = find_reference(
    "gtap7_3x3", "gams", form="mcp", mode="altertax", ifsub=0, fbep="zero"
)
REF = None if _FOLDER is None else _FOLDER / "out.gdx"
# Since MAR-163 the seed refuses a missing GDX: skip without the reference.
pytestmark = pytest.mark.skipif(
    REF is None or not REF.exists(), reason="gtap7_3x3 altertax GAMS reference absent"
)


def _build_and_seed(p):
    from equilibria.templates.gtap.gtap_block_model import GTAPBlockMultiPeriodModel

    rr = list(p.sets.r)[-1]
    mp = GTAPBlockMultiPeriodModel(p.sets, p, None, residual_region=rr)
    m = mp.build_sets()
    mp.build_vars(m)
    mp.build_equations_intra(m, "base")
    mp.build_equations_intra(m, "check")
    mp.build_equations_intra(m, "shock")
    mp.build_equations_fisher(m)
    mp.seed_all_periods(m, REF)
    return m, p.sets.r


@pytest.mark.needs_gdxdump
def test_fisher_rgdpmp_zero_at_gams_point():
    p = _load_3x3_params()
    m, regions = _build_and_seed(p)
    # eq_rgdpmp[*,shock] must give residual ~0 (base is now in the system)
    worst = max(
        abs(pv(m.eq_rgdpmp[r, "shock"].body) - float(m.eq_rgdpmp[r, "shock"].lower))
        for r in regions
    )
    assert worst < 1e-3, f"eq_rgdpmp shock residual {worst} > 1e-3"


@pytest.mark.needs_gdxdump
def test_fisher_pabs_pfact_pwfact_are_cross_period_rows():
    """eq_pabs/eq_pfact/eq_pwfact at shock must reference live base-period Vars.

    Detection: seed from GAMS (residuals ~0), then scale all base-period pa/xaa/pf/xf
    by a large factor (5x).  A cross-period row reacts → shock residual becomes >> 0.
    A constant-frozen row does NOT react → shock residual stays ~0.
    We assert the residual REACTS (> 0.1) to prove the constraint is live.
    """
    p = _load_3x3_params()
    m, regions = _build_and_seed(p)

    fd_agents = ("hhd", "gov", "inv", "tmg")
    SCALE = 5.0

    # Save residuals before perturbation (should be ~0 at GAMS seed point)
    def _resid_pabs(r):
        c = m.eq_pabs[r, "shock"]
        return abs(pv(c.body) - float(c.lower))

    def _resid_pfact(r):
        c = m.eq_pfact[r, "shock"]
        return abs(pv(c.body) - float(c.lower))

    def _resid_pwfact():
        c = m.eq_pwfact["shock"]
        return abs(pv(c.body) - float(c.lower))

    # At GAMS seed, all residuals should be ~0
    for r in regions:
        assert _resid_pabs(r) < 1e-3, (
            f"eq_pabs[{r},shock] pre-perturb resid too large: {_resid_pabs(r)}"
        )
        assert _resid_pfact(r) < 1e-3, (
            f"eq_pfact[{r},shock] pre-perturb resid too large: {_resid_pfact(r)}"
        )
    assert _resid_pwfact() < 1e-3, (
        f"eq_pwfact[shock] pre-perturb resid too large: {_resid_pwfact()}"
    )

    # Perturb ALL base-period pa/xaa/pf/xf by SCALE (far from equilibrium).
    # A cross-period Fisher row uses m.pa[r,i,fd,'base'] → residual grows.
    # A frozen-constant row is unaffected → residual stays ~0 (BUG).
    for r in regions:
        for i in m.i:
            for a in fd_agents:
                with contextlib.suppress(KeyError, AttributeError):
                    m.pa[r, i, a, "base"].set_value(pv(m.pa[r, i, a, "base"]) * SCALE)
                with contextlib.suppress(KeyError, AttributeError):
                    m.xaa[r, i, a, "base"].set_value(pv(m.xaa[r, i, a, "base"]) * SCALE)
        for f in m.f:
            for a in m.a:
                with contextlib.suppress(KeyError, AttributeError):
                    m.pf[r, f, a, "base"].set_value(pv(m.pf[r, f, a, "base"]) * SCALE)
                with contextlib.suppress(KeyError, AttributeError):
                    m.xf[r, f, a, "base"].set_value(pv(m.xf[r, f, a, "base"]) * SCALE)

    # After perturbation: residuals must REACT (prove the constraint is live/cross-period).
    #
    # The wide cross-period sums are named by auxiliary variables (build_equations_fisher's
    # `_named`, which keeps these rows' Hessian linear in their width instead of quadratic).
    # So the Fisher row itself no longer reads pa/xaa/pf/xf — it reads the aggregate, and the
    # aggregate's OWN row reads the base-period Vars. The coupling is intact but lives one row
    # over, so the perturbation reaches the Fisher row only once the aggregates are recomputed.
    #
    # Both halves are asserted: the defining rows must break (they see the perturbation), and
    # after refreshing, the Fisher rows must break too (they see the aggregates). A row frozen
    # onto construction-time constants would fail both.
    from equilibria.templates.gtap.gtap_block_model import GTAPBlockMultiPeriodModel

    _aggs = getattr(m, "_fisher_aggregates", {})
    assert _aggs, "build_equations_fisher must expose its named aggregates on m"
    _defining_worst = max(
        abs(pv(_con[_idx].body))
        for _n, (_var, _defs) in _aggs.items()
        if (_con := getattr(m, "eq_" + _n, None)) is not None
        for _idx in _defs
        if _idx in _con
    )
    assert _defining_worst > 0.1, (
        f"the aggregates' defining rows did NOT react to the base-period perturbation "
        f"(worst={_defining_worst:.4e}): they are not reading live base-period Vars"
    )
    GTAPBlockMultiPeriodModel.refresh_fisher_aggregates(m)

    pabs_worst = max(_resid_pabs(r) for r in regions)
    pfact_worst = max(_resid_pfact(r) for r in regions)
    pwfact_resid = _resid_pwfact()

    assert pabs_worst > 0.1, (
        f"eq_pabs shock residual did NOT react to base-period perturbation "
        f"(worst={pabs_worst:.4e}): constraint still uses frozen constants instead of "
        f"live m.pa/m.xaa['base'] Vars — fix build_equations_fisher to add cross-period rows"
    )
    assert pfact_worst > 0.1, (
        f"eq_pfact shock residual did NOT react to base-period perturbation "
        f"(worst={pfact_worst:.4e}): constraint still uses frozen pf0/xf0/mqfactr_bb constants — "
        f"fix build_equations_fisher to add cross-period rows"
    )
    assert pwfact_resid > 0.1, (
        f"eq_pwfact shock residual did NOT react to base-period perturbation "
        f"(resid={pwfact_resid:.4e}): constraint still uses frozen pf0/xf0/mqfactw_bb constants — "
        f"fix build_equations_fisher to add cross-period rows"
    )

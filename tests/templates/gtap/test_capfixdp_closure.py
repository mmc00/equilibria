"""capFixDp closure (dpsave↔del_tbalry: betaS endogenous, trade balance fixed) — tests.

The GEMPACK fixture used `swap dpsave(r)=del_tbalry(r)` (saving distribution endogenous,
real trade balance fixed). Our capFix `savf=pigbl·savf_bar` IS the trade-balance-fixed
condition; the only difference is betaS: fixed (capFix) vs free (capFixDp).
"""

import contextlib
import io
from pathlib import Path

import pytest
from pyomo.environ import Var
from tests.templates.gtap._routes import ROUTES, solve

from equilibria.sources import dataset_dir, reference
from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

DS = dataset_dir("gtap7_3x3")


def _build(sf):
    from equilibria.templates.gtap import GTAPParameters
    from equilibria.templates.gtap.gtap_block_model import build_block_model

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DS / "basedata.har",
        sets_path=DS / "sets.har",
        default_path=DS / "default.prm",
        baserate_path=DS / "baserate.har",
    )
    gc = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        if_sub=False,
        savf_flag=sf,
        va_subsidy_basis="gempack",
    )
    with (
        contextlib.redirect_stderr(io.StringIO()),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        m, mp = build_block_model(p, p.sets, gc, list(p.sets.r)[-1])
    return m


def test_capfixdp_is_valid_savf_flag():
    gc = GTAPClosureConfig(name="base", closure_type="MCP", savf_flag="capFixDp")
    assert gc.savf_flag == "capFixDp"


def test_capfixdp_betas_is_variable():
    m = _build("capFixDp")
    assert hasattr(m, "betas") and isinstance(m.betas, Var), (
        "capFixDp: betas must be a Var"
    )


def test_capfix_betas_not_a_variable():
    m = _build("capFix")
    b = getattr(m, "betas", None)
    assert b is None or not isinstance(b, Var), "capFix: betas stays a folded Param"


def test_capfixdp_eq_phi_rsav_live_betas():
    # eq_phi + eq_rsav must carry the endogenous betas Var symbolically (not a frozen number).
    m = _build("capFixDp")
    body = " ".join(str(m.eq_phi[k].body) for k in m.eq_phi)
    body += " ".join(str(m.eq_rsav[k].body) for k in m.eq_rsav)
    assert "betas" in body, "capFixDp: eq_phi/eq_rsav must reference the betas Var"


# seed and benchmark: the GAMS MCP reference with FBEP split out, so Python takes
# the data's subsidy sign (the default "gams" basis keeps the old sign, #191)
REF = (
    reference("gtap7_3x3", "gams", form="mcp", mode="gtap", ifsub=1, fbep="header")
    / "out.gdx"
)


def _solve(sf, route="core"):
    from equilibria.templates.gtap import GTAPParameters

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DS / "basedata.har",
        sets_path=DS / "sets.har",
        default_path=DS / "default.prm",
        baserate_path=DS / "baserate.har",
    )
    gc = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        if_sub=False,
        savf_flag=sf,
        va_subsidy_basis="gempack",
    )
    with (
        contextlib.redirect_stderr(io.StringIO()),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        s = solve(
            route,
            p,
            gc,
            list(p.sets.r)[-1],
            base_calibrated=True,
            ref_gdx=REF,
            skip_base_solve=True,
            mode="gtap",
        )
    return s.model, max(s.codes.values())


@pytest.mark.needs_path
@pytest.mark.parametrize("route", ROUTES)
def test_capfixdp_solves_code1(route):
    # capFixDp CONVERGES (the betaS-endogenous swap re-squares the MCP 1-for-1).
    _m, code = _solve("capFixDp", route)
    assert code == 1, f"capFixDp shock must converge (code=1), got {code}"


@pytest.mark.needs_path
@pytest.mark.parametrize("route", ROUTES)
def test_capfixdp_welfare_undefined_is_nan_not_the_seed(route):
    # The runaway saving leaves us < 0 in some region, so u = uh^a·ug^b·us^c has no
    # real value there: the driver reports NaN, not the seed 1.0 (and does not crash).
    # Which regions run away is not fixed: this closure has more than one point that
    # solves every equation (USA alone, or USA and EU_28), and the scaling PATH gets
    # decides which one it reaches.
    import math

    m, _ = _solve("capFixDp", route)
    us = {r: m.us[r, "shock"].value for r in ("USA", "EU_28", "ROW")}
    undefined = {r for r, v in us.items() if v < 0}
    assert undefined, us
    for r in us:
        assert math.isnan(m.u[r, "shock"].value) == (r in undefined), (r, us)


@pytest.mark.xfail(
    reason="capFixDp converges but the free betaS runs away (qsave USA -99%, EU -141%; "
    "match vs GEMPACK 34% << capFix 96.3%). Freeing the saving distribution alone does "
    "NOT reproduce the fixture's dpsave↔del_tbalry equilibrium — the swap needs the real "
    "del_tbalry equation (trade balance as %-of-world-income), not just betaS free + capFix "
    "savf. Anchoring betaS at base/residual did not tame it. Hypothesis refuted by measurement.",
    strict=True,
)
@pytest.mark.parametrize("route", ROUTES)
def test_capfixdp_matches_gempack_savings(route):
    from pyomo.environ import value as V

    m, code = _solve("capFixDp", route)
    assert code == 1
    # GEMPACK EU qsave -10%: capFixDp should land near it (within a few pp), NOT blow up.
    b = float(V(m.rsav[("EU_28", "base")]))
    s = float(V(m.rsav[("EU_28", "shock")]))
    eu = 100 * (s / b - 1)
    assert -20.0 < eu < -2.0, f"capFixDp qsave EU should approach GEMPACK -10, got {eu}"

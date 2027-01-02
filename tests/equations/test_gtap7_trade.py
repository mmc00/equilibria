"""Armington demands, bilateral trade and transport margins of GTAP v7 (MAR-329)."""

import pytest

from equilibria.equations import show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.gtap import ClosureConfig, load

EQUATIONS = [
    "eq_xaa_activity", "eq_xaa_hhd", "eq_xaa_gov", "eq_xaa_inv", "eq_xaa_tmg",
    "eq_dintxeq", "eq_mintxeq", "eq_xda", "eq_xma", "eq_xd_agg", "eq_xmt_agg", "eq_paa",
    "eq_xwmg", "eq_xmgm", "eq_pwmg", "eq_xtmg", "eq_ptmg", "eq_xweq", "eq_pmteq",
    "eq_pmeq", "eq_pmcifeq", "eq_pefobeq", "eq_peeq", "eq_peteq", "eq_pdeq",
]  # fmt: skip
PLAIN, SUBSTITUTED = (ClosureConfig.gtap_default(if_sub=sub) for sub in (False, True))
GAMS = ClosureConfig.gtap_default(unit_sigma="gams")


def latex_of(equation, case="ordinary", closure=None):
    return to_latex(gtap7.describe("trade", case, closure)[equation])


def test_the_equations_of_the_block():
    shown = show("gtap7:trade").equations
    assert [e.name for e in shown] == EQUATIONS
    assert all(e.description for e in shown)


@pytest.mark.parametrize("closure", [PLAIN, SUBSTITUTED], ids=["plain", "substituted"])
@pytest.mark.parametrize("case", ["ordinary", "unit", "destinations", "shifters"])
def test_formulas_equal_the_model_on_the_sample(case, closure):
    gaps = gtap7.check("trade", gtap7.sample(case), closure)
    assert list(gaps) == EQUATIONS
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


@pytest.mark.parametrize(
    "closure", [PLAIN, SUBSTITUTED, GAMS], ids=["plain", "substituted", "gams"]
)
@pytest.mark.parametrize("dataset", ["nus333", "9x10"])
def test_formulas_equal_the_model_on_real_data(dataset, closure):
    gaps = gtap7.check("trade", load(dataset), closure)
    assert list(gaps) == EQUATIONS
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


@pytest.mark.parametrize("equation", ["eq_paa", "eq_ptmg", "eq_xaa_tmg"])
def test_an_elasticity_of_1_in_the_1_01_closure(equation):
    gaps = gtap7.check(equation, gtap7.sample("unit"), GAMS)
    assert gaps[equation] < 1e-9
    (shown,) = show(f"gtap7:{equation}", closure=GAMS).equations
    assert any("elasticity equal to 1" in n for n in shown.notes)


def test_shares_and_elasticities_keep_their_names():
    assert latex_of("eq_xda").startswith(
        r"\mathit{xda}_{r,i,\mathit{aa}} = \mathit{alphad}_{r,i,\mathit{aa}}"
    )
    assert latex_of("eq_xda").endswith(r"^{\mathit{esubd}_{r,i}}")
    assert r"\mathit{alphaa\_tmg}_{r,i}" in latex_of("eq_xaa_tmg")
    assert r"^{1 - \mathit{esubm}_{r,i}}" in latex_of("eq_pmteq")


def test_a_partner_is_not_the_region_itself():
    assert latex_of("eq_pmcifeq").startswith(r"\mathit{pmcif}_{\mathit{rp},i,r}")
    assert latex_of("eq_xweq").startswith(
        r"\mathit{xw}_{\mathit{rp},i,r} = \mathit{import\_source\_share}_{r,i,\mathit{rp}}"
    )


def test_sums_over_every_route_margin_and_agent():
    assert r"\sum_{r,i,\mathit{rp}}" in latex_of("eq_xtmg")
    assert r"\sum_{m}" in latex_of("eq_pwmg")
    assert r"\sum_{\mathit{aa}}" in latex_of("eq_pdeq")
    (shown,) = show("gtap7:eq_pdeq").equations
    assert any("buys no domestic good" in n for n in shown.notes)


def test_destinations_and_goods_with_no_margin():
    assert latex_of("eq_peeq") == (
        r"\mathit{pe}_{r,i,\mathit{rp}} = \mathit{pet}_{r,i}"
    )
    assert latex_of("eq_peeq", "destinations").endswith(r"^{\mathit{omegaw}_{r,i}}")
    assert latex_of("eq_ptmg", "no_margin") == r"\mathit{ptmg}_{m} = \mathit{pnum}"


def test_substitution_writes_the_taxes_in_the_demand_for_imports():
    assert r"\mathit{imptx}" not in latex_of("eq_xweq")
    assert r"\mathit{imptx}" in latex_of("eq_xweq", closure=SUBSTITUTED)
    (shown,) = show("gtap7:eq_xweq", closure=SUBSTITUTED).equations
    assert "rtxs is the rate in the data: a shock to exptx is an error here" in (
        shown.notes
    )


def test_gams_has_the_exporter_first_in_its_share():
    (shown,) = show("gtap7:eq_xweq", names="gams").equations
    assert r"\mathit{amw}_{\mathit{rp},i,r}" in shown.latex


def test_one_name_for_two_keeps_the_names_of_the_code():
    for names in ("gams", "gempack"):
        (shown,) = show("gtap7:eq_xaa_hhd", names=names).equations
        assert shown.latex == latex_of("eq_xaa_hhd")
        assert shown.untranslated == ["xaa", "xc"]

"""ShockBlock, fase 2: imptx, prdtx_rai, fcttx, dintx_tgt, mintx_tgt, kappaf, exptx,
pop, lambdaf, axp, lambdam, lambdamg.

Cada instrumento es una Var FIJA en su benchmark, registrada, y las ecuaciones que
lo usan lo leen como Var: moverlo mueve su residuo. Si una ecuacion horneara el
literal, un shock en la celda 'shock' no entraria al modelo. Sin solver: gtap7_3x3.
"""

import pathlib

import pytest

from equilibria.sources import dataset_dir

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATASET = dataset_dir("gtap7_3x3")

# instrumento -> ecuaciones que tienen que leerlo
READERS = {
    "imptx": ("eq_pmeq", "eq_ytax"),
    "prdtx_rai": ("eq_pp_rai", "eq_ytax"),
    "fcttx": ("eq_pfaeq", "eq_ytax"),
    "dintx_tgt": ("eq_dintxeq", "eq_ytax"),
    "mintx_tgt": ("eq_mintxeq", "eq_ytax"),
    # tinc -> kappaf: pfy, recaudacion dt y arent (model.gms:1121/684/1145).
    # eq_pfeq lo lee inline (pf*(1-kappaf)) solo con omegaf finito; en gtap7_3x3
    # default.prm todos los factores tienen omegaf infinito y pfeq usa pfy.
    "kappaf": ("eq_pfyeq", "eq_ytax", "eq_arent"),
    # txs -> exptx: pefob y recaudacion et (model.gms:1034/676).
    "exptx": ("eq_pefobeq", "eq_ytax"),
    # pop -> pop: demanda CDE por habitante (zcons, uh; model.gms:764), ug, us
    # (826, 750) y ev/cv (1324/1330).
    "pop": ("eq_zcons", "eq_uh", "eq_ug", "eq_us", "eq_ev", "eq_cv"),
    "lambdaf": ("eq_xfeq", "eq_pvaeq"),
    "axp": ("eq_nd", "eq_pxeq"),
    "lambdam": ("eq_xweq", "eq_pmteq"),
    # atd -> lambdamg: demanda de margenes y su precio (model.gms:1000/1007).
    "lambdamg": ("eq_xmgm", "eq_pwmg"),
}


def _params():
    from equilibria.templates.gtap import GTAPParameters

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DATASET / "basedata.har",
        sets_path=DATASET / "sets.har",
        default_path=DATASET / "default.prm",
        baserate_path=DATASET / "baserate.har",
    )
    return p


def _single_period(p):
    from equilibria.templates.gtap.gtap_block_model import build_block_single_period
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    gc = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=False,
        numeraire="pnum",
    )
    return build_block_single_period(p, p.sets, gc, list(p.sets.r)[-1])


@pytest.fixture(scope="module")
def sp():
    return _single_period(_params())


@pytest.mark.parametrize("name", sorted(READERS))
def test_es_instrumento_registrado_y_fijo(sp, name):
    from pyomo.environ import Var

    from equilibria.blocks.gtap.shock import SHOCK_INSTRUMENTS

    assert name in SHOCK_INSTRUMENTS
    assert name in sp._exogenous_instruments
    var = getattr(sp, name)
    assert var.ctype is Var
    assert len(var) > 0, f"{name} sin celdas"
    assert all(vd.fixed for vd in var.values()), f"{name} con celdas libres"


@pytest.mark.parametrize(
    ("name", "eq"), [(n, e) for n, eqs in READERS.items() for e in eqs]
)
def test_la_ecuacion_lee_el_instrumento(sp, name, eq):
    """Mover el instrumento (todas sus celdas) tiene que mover algun residuo de eq."""
    from pyomo.environ import value

    var = getattr(sp, name)
    con = getattr(sp, eq)
    antes = {k: float(value(cd.body)) for k, cd in con.items()}
    orig = {k: float(value(vd)) for k, vd in var.items()}
    try:
        for k, vd in var.items():
            vd.set_value(orig[k] * 1.1 + 0.05)
        cambian = sum(
            abs(float(value(cd.body)) - antes[k]) > 1e-9 for k, cd in con.items()
        )
    finally:
        for k, vd in var.items():
            vd.set_value(orig[k])
    assert cambian > 0, f"{eq} no lee {name}: el shock no entraria"


@pytest.mark.parametrize("endogena", ["dintx", "mintx"])
def test_eq_ytax_no_acopla_la_tasa_endogena(sp, endogena):
    """eq_ytax lee la tasa del instrumento fijo (dintx_tgt/mintx_tgt), no la Var.

    En GAMS dintx esta fijo por periodo: en ytaxeq es una constante. Leer la Var
    endogena da la misma solucion pero agrega 2700 acoples en 15x10 y PATH cae en
    otra raiz (pure ifSUB=1 shock 100% -> 88,34%, pft[USA,Land] en su piso).
    """
    from pyomo.core.expr.visitor import identify_variables

    acoplan = [
        k
        for k, cd in sp.eq_ytax.items()
        if any(
            v.parent_component() is getattr(sp, endogena)
            for v in identify_variables(cd.body)
        )
    ]
    assert not acoplan, acoplan[:3]


def _without_income_tax(p, region, factor):
    """The same data with no income tax on ``factor`` in ``region`` (EVOS = EVFB)."""
    for key, evfb in p.benchmark.evfb.items():
        if key[:2] == (region, factor):
            p.benchmark.evos[key] = evfb
            p.taxes.kappaf_activity.pop(key, None)
    return p


def test_a_new_income_tax_enters_the_revenue():
    """A shock can create an income tax where the data have none, so eq_ytax["dt"]
    reads kappaf in every active cell, as GAMS does (ytaxeq, model.gms:684:
    ``sum((fp,a)$xfFlag(r,fp,a), kappaf*pf*xf/xScale)``)."""
    from pyomo.environ import value

    p = _params()
    region, factor = next(k[:2] for k, v in p.benchmark.evfb.items() if v > 0)
    m = _single_period(_without_income_tax(p, region, factor))
    cells = [(region, factor, a) for a in m.a if value(m.xfflag[region, factor, a]) > 0]
    assert cells
    assert all(value(m.kappaf[c]) == 0.0 for c in cells)

    row = m.eq_ytax[region, "dt"]
    before = value(row.body)
    for c in cells:
        m.kappaf[c].set_value(0.1)
    revenue = sum(
        0.1 * value(m.pf[c]) * value(m.xf[c]) / value(m.xscale[region, c[2]])
        for c in cells
    )
    assert revenue > 0
    assert abs(value(row.body) - before) == pytest.approx(revenue, rel=1e-9)


def test_a_zero_income_tax_stays_zero_when_other_activities_pay():
    """kappaf is the rate of each cell, (EVFB - EVOS)/EVFB (cal.gms). An activity
    with no tax keeps 0: it does not take the average rate of its factor."""
    from pyomo.environ import value

    p = _params()
    cell = next(k for k, v in p.benchmark.evfb.items() if v > 0 and k[1] == "UnSkLab")
    p.benchmark.evos[cell] = p.benchmark.evfb[cell]
    p.taxes = type(p.taxes)()
    p.taxes.load_from_har(DATASET / "baserate.har", p.sets, p.benchmark)

    m = _single_period(p)
    others = [
        k
        for k, v in p.benchmark.evfb.items()
        if v > 0 and k[:2] == cell[:2] and k != cell
    ]
    assert value(m.kappaf[cell]) == 0.0
    assert others
    assert all(value(m.kappaf[k]) > 0 for k in others)
    assert value(m.pf[cell]) == pytest.approx(1.0)

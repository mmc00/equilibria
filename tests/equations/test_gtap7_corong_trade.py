"""Armington demands, bilateral trade and transport margins, against Corong et al. (2017) in
percentage changes: equations 4, 8 to 10, 33 to 35, 39 to 41, 44 to 59."""

import itertools
import math

import pytest

from equilibria.equations.tree import refs
from tests.equations.test_gtap7_corong import STEP, linear, same

Levels = dict[tuple[str, ...], float]  # by name and labels


def cells(m, *letters):
    for labels in itertools.product(*(m.sets[x] for x in letters)):
        yield dict(zip(letters, labels, strict=True))


def power(rate):
    """The percentage change of ``1 + rate`` for one of ``rate``."""
    return rate / (1 + rate)


def shares(values):
    return {k: x / sum(values.values()) for k, x in values.items()}


def price_index(m, equation, cell, price, key):
    """The percentage change of ``price``, which ``equation`` solves, for one of ``key``.

    With an elasticity of 1 the equation is already in logs."""
    form = m.forms[equation]
    with m.block.named():  # the weights and the constant of the index in logs
        m.block.describe(equation, m.model, cell)
    in_logs = "c" in {r.name for r in refs(form.rhs)}

    def slope(name):
        ends = []
        for factor in (1 + STEP, 1 - STEP):
            moved = {name: m.value(*name) * factor}
            left, right = (m.side(t, cell, moved) for t in (form.lhs, form.rhs))
            ends.append(right - left if in_logs else math.log(right) - math.log(left))
        return ends[0] - ends[1]

    return slope(key) / -slope(price)


def test_eq_4_intermediate_demand():
    """qfa = -afa + qint - ESUBC (pfa - afa - pint)."""
    m = linear("trade", "ordinary")
    for c in cells(m, "r", "i", "a"):
        r, i, a = c.values()
        sigma = m.value("sigmand", r, a)
        article = {
            ("xaa", r, i, a): -1,
            ("lambdaio", r, i, a): sigma - 1,
            ("nd", r, a): 1,
            ("pa", r, i, a): -sigma,
            ("pnd", r, a): sigma,
        }
        same(m.coefficients("eq_xaa_activity", c), article, but=("p_io", "sigmand"))


@pytest.mark.parametrize("case", ["ordinary", "unit"])
@pytest.mark.parametrize(
    ("equation", "quantity", "tax", "price"),
    [("eq_xda", "xda", "dintx", "pd"), ("eq_xma", "xma", "mintx", "pmt")],
)
def test_eqs_8_9_and_those_of_the_other_agents(equation, quantity, tax, price, case):
    """qfd = qfa - ESUBD (pfd - pfa), and the same for imports and for each agent."""
    m = linear("trade", case)
    for c in cells(m, "r", "i", "aa"):
        r, i, aa = c.values()
        if quantity == "xma" and aa == "tmg":
            continue  # a margin is sold by a region, not imported
        sigma = m.value("esubd", r, i)
        article = {
            (quantity, r, i, aa): -1,
            ("xaa", r, i, aa): 1,
            ("pa", r, i, aa): sigma,
            (price, r, i): -sigma,
            (tax, r, i, aa): -sigma * power(m.value(tax, r, i, aa)),
        }
        found = m.coefficients(equation, c)
        same(found, article, but=("alphad", "alpham", "esubd"))


@pytest.mark.parametrize("case", ["ordinary", "unit"])
def test_eqs_10_35_41_and_46_price_of_a_good_for_each_agent(case):
    """pfa = (1 - FMSHR) pfd + FMSHR pfm, where FMSHR is the share of imports in value."""
    m = linear("trade", case)
    for c in cells(m, "r", "i", "aa"):
        r, i, aa = c.values()
        buys = {"xda": ("dintx", "pd", "alphad"), "xma": ("mintx", "pmt", "alpham")}
        spent = {}
        for quantity, (tax, price, _) in buys.items():
            paid = (1 + m.value(tax, r, i, aa)) * m.value(price, r, i)
            demand = m.forms[f"eq_{quantity}"].rhs
            spent[quantity] = paid * m.side(demand, c)
            if case == "unit":  # the weights of the index are those of the base
                spent[quantity] = m.value(buys[quantity][2], r, i, aa)
        share = shares(spent)
        own = ("pa", r, i, aa)
        for quantity, (tax, price, _) in buys.items():
            rate = power(m.value(tax, r, i, aa))
            found = price_index(m, "eq_paa", c, own, (price, r, i))
            assert found == pytest.approx(share[quantity], abs=1e-7)
            found = price_index(m, "eq_paa", c, own, (tax, r, i, aa))
            assert found == pytest.approx(share[quantity] * rate, abs=1e-7)


@pytest.mark.parametrize(
    ("equation", "total", "part"),
    [
        ("eq_xmt_agg", "xmt", "xma"),
        ("eq_pdeq", "xds", "xda"),
        ("eq_xd_agg", "xd", "xda"),
    ],
)
def test_eqs_47_and_58_markets_of_imports_and_of_domestic_goods(equation, total, part):
    m = linear("trade", "ordinary")
    for c in cells(m, "r", "i"):
        r, i = c.values()
        share = shares({
            aa: m.value(part, r, i, aa) / m.value("xscale", r, aa) for aa in m.sets["aa"]
        })  # fmt: skip
        article: Levels = {(total, r, i): -1}
        article |= {(part, r, i, aa): x for aa, x in share.items()}
        same(m.coefficients(equation, c), article, but=("xscale",))


def test_eq_48_imports_by_source():
    """qxs = -ams + qms - ESUBM (pmds - ams - pms)."""
    m = linear("trade", "ordinary")
    for c in cells(m, "rp", "i", "r"):
        rp, i, r = c.values()
        sigma = m.value("esubm", r, i)
        article = {
            ("xw", rp, i, r): -1,
            ("lambdam", rp, i, r): sigma - 1,
            ("xmt", r, i): 1,
            ("pm", rp, i, r): -sigma,
            ("pmt", r, i): sigma,
        }
        found = m.coefficients("eq_xweq", c)
        same(found, article, but=("import_source_share", "esubm"))


@pytest.mark.parametrize("case", ["ordinary", "unit"])
def test_eq_49_price_of_imports(case):
    """pms = the sum of MSHRS (pmds - ams), with the shares in value."""
    m = linear("trade", case)
    for c in cells(m, "r", "i"):
        r, i = c.values()
        spent = {}
        for rp in m.sets["rp"]:
            flow = m.side(m.forms["eq_xweq"].rhs, {"rp": rp, "i": i, "r": r})
            spent[rp] = m.value("pm", rp, i, r) * flow
            if case == "unit":
                spent[rp] = m.value("import_source_share", r, i, rp)
        own = ("pmt", r, i)
        for rp, share in shares(spent).items():
            for name, sign in (("pm", 1), ("lambdam", -1)):
                found = price_index(m, "eq_pmteq", c, own, (name, rp, i, r))
                assert found == pytest.approx(sign * share, abs=1e-7)


def test_eq_50_margins_of_a_route():
    """qtmfsd = qxs - atmfsd."""
    m = linear("trade", "ordinary")
    for c in cells(m, "m", "r", "i", "rp"):
        k, r, i, rp = c.values()
        article: Levels = {
            ("xmgm", k, r, i, rp): -1,
            ("xwmg", r, i, rp): 1,
            ("lambdamg", k, r, i, rp): -1,
        }
        same(m.coefficients("eq_xmgm", c), article, but=("amgm",))
    for c in cells(m, "r", "i", "rp"):
        article = {("xwmg", *c.values()): -1, ("xw", *c.values()): 1}
        same(m.coefficients("eq_xwmg", c), article, but=("tmarg",))


def test_eq_51_cost_of_transport():
    """ptrans = the sum of VTFSD_MSH (pt - atmfsd)."""
    m = linear("trade", "ordinary")
    for c in cells(m, "r", "i", "rp"):
        r, i, rp = c.values()
        share = shares({
            k: m.value("amgm", k, r, i, rp) * m.value("ptmg", k)
            / m.value("lambdamg", k, r, i, rp)
            for k in m.sets["m"]
        })  # fmt: skip
        article: Levels = {("pwmg", r, i, rp): -1}
        for k, x in share.items():
            article |= {("ptmg", k): x, ("lambdamg", k, r, i, rp): -x}
        same(m.coefficients("eq_pwmg", c), article, but=("amgm",))


def test_eq_52_world_demand_for_a_margin():
    m = linear("trade", "ordinary")
    for c in cells(m, "m"):
        routes = [tuple(x.values()) for x in cells(m, "r", "i", "rp")]
        share = shares({x: m.value("xmgm", c["m"], *x) for x in routes})
        article: Levels = {("xtmg", c["m"]): -1}
        article |= {("xmgm", c["m"], *x): part for x, part in share.items()}
        same(m.coefficients("eq_xtmg", c), article)


def test_eq_53_supply_of_margins():
    """qst = qtm - ESUBS (pds - pt)."""
    m = linear("trade", "ordinary")
    for c in cells(m, "r", "i"):
        r, i = c.values()
        sigma = m.value("sigmam", i)
        article: Levels = {
            ("xaa", r, i, "tmg"): -1,
            ("xtmg", i): 1,
            ("ptmg", i): sigma,
            ("pa", r, i, "tmg"): -sigma,
        }
        same(m.coefficients("eq_xaa_tmg", c), article, but=("alphaa_tmg", "sigmam"))


@pytest.mark.parametrize("case", ["ordinary", "unit"])
def test_eq_54_world_price_of_a_margin(case):
    """pt = the sum of VTSUPPSHR pds, with the shares in value."""
    m = linear("trade", case)
    for c in cells(m, "m"):
        k = c["m"]
        sold = {}
        for r in m.sets["r"]:
            supply = m.side(m.forms["eq_xaa_tmg"].rhs, {"r": r, "i": k})
            sold[r] = m.value("pa", r, k, "tmg") * supply
            if case == "unit":
                sold[r] = m.value("alphaa_tmg", r, k)
        for r, share in shares(sold).items():
            found = price_index(m, "eq_ptmg", c, ("ptmg", k), ("pa", r, k, "tmg"))
            assert found == pytest.approx(share, abs=1e-7)


def test_eqs_55_to_57_prices_of_a_route():
    """pfob = pds + txs; pcif = FOBSHR pfob + TRNSHR ptrans; pmds = pcif + tms."""
    m = linear("trade", "ordinary")
    for c in cells(m, "r", "i", "rp"):
        k = tuple(c.values())
        article = {
            ("pefob", *k): -1,
            ("pe", *k): 1,
            ("exptx", *k): power(m.value("exptx", *k)),
        }
        same(m.coefficients("eq_pefobeq", c), article)
        same(
            m.coefficients("eq_peeq", c), {("pe", *k): -1, ("pet", *k[:2]): 1}
        )  # one price for every destination
    for c in cells(m, "rp", "i", "r"):
        k = tuple(c.values())
        share = shares({
            "pefob": m.value("pefob", *k),
            "pwmg": m.value("pwmg", *k) * m.value("tmarg", *k),
        })  # fmt: skip
        article = {("pmcif", *k): -1} | {(n, *k): x for n, x in share.items()}
        same(m.coefficients("eq_pmcifeq", c), article, but=("tmarg",))
        article = {
            ("pm", *k): -1,
            ("pmcif", *k): 1,
            ("imptx", *k): power(m.value("imptx", *k)),
        }
        same(m.coefficients("eq_pmeq", c), article)


def test_eq_59_exports_by_destination():
    m = linear("trade", "ordinary")
    for c in cells(m, "r", "i"):
        r, i = c.values()
        share = shares({rp: m.value("xw", r, i, rp) for rp in m.sets["rp"]})
        article: Levels = {("xet", r, i): -1}
        article |= {("xw", r, i, rp): x for rp, x in share.items()}
        same(m.coefficients("eq_peteq", c), article)

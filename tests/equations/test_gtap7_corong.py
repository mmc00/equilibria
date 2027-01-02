"""The printed formulas in percentage changes, against Corong et al. (2017).

The article (JGEA 2(1), DOI 10.21642/JGEA.020101AF) and its TABLO code write the model in
percentage changes, and equilibria in levels. Here each formula is turned into percentage
changes (its log-derivatives), and every coefficient has to be the one of the article."""

import itertools
import math
from functools import cache

import pytest

from equilibria.equations.models import gtap7
from equilibria.equations.models.levels import random_levels
from equilibria.equations.tree import evaluate
from equilibria.gtap import ClosureConfig

STEP = 1e-5


class Linear:
    """The formulas of one block and case, at random levels."""

    def __init__(self, block, case, saving="capFlex"):
        closure = ClosureConfig.gtap_default(savf_flag=saving)
        self.block = gtap7._Block(block, gtap7.sample(case), closure)
        self.forms = gtap7.describe(block, case, closure)
        _, self.model = random_levels(self.block.model, gtap7._ZERO_IN_THE_DATA)
        self.sets = self.block.sets(self.model)

    def value(self, name, *labels):
        return gtap7._look(self.block, self.model, name, labels)

    def cells(self, *letters):
        sets = self.block.params.sets
        for labels in itertools.product(*(getattr(sets, x) for x in letters)):
            yield dict(zip(letters, labels, strict=True))

    def side(self, tree, cell, given=None, seen=None):
        def look(name, labels):
            key = (name, *labels)
            if seen is not None:
                seen.add(key)
            return given[key] if given and key in given else self.value(*key)

        return evaluate(tree, cell, look, self.sets)

    def coefficients(self, equation, cell, given=None):
        """d ln(right) - d ln(left) for each level. ``given`` replaces some of them."""
        form, given, seen = self.forms[equation], given or {}, set()
        for tree in (form.lhs, form.rhs):
            self.side(tree, cell, given, seen)
        out = {}
        for key in seen:
            level = given.get(key, self.value(*key))
            ends = []
            for factor in (1 + STEP, 1 - STEP):
                moved = {**given, key: level * factor}
                left, right = (
                    math.log(self.side(t, cell, moved)) for t in (form.lhs, form.rhs)
                )
                ends.append(right - left)
            out[key] = (ends[0] - ends[1]) / (math.log1p(STEP) - math.log1p(-STEP))
        return out


linear = cache(Linear)


def same(found, article, but=()):
    """Every coefficient is that of the article. ``but`` names what is not a variable of it:
    the shares, scales and elasticities of the levels form."""
    found = {k: v for k, v in found.items() if k[0] not in but}
    assert set(found) == set(article)
    assert found == pytest.approx(article, abs=1e-8)


def test_eq_6_demand_for_factors():
    m = linear("factors", "ordinary")
    for c in m.cells("r", "f", "a"):
        r, f, a = c.values()
        sigma = m.value("sigmav", r, a)  # qfe = qva - afe - ESUBVA (pfe - afe - pva)
        article = {
            ("xf", r, f, a): -1,
            ("va", r, a): 1,
            ("lambdaf", r, f, a): sigma - 1,
            ("pfa", r, f, a): -sigma,
            ("pva", r, a): sigma,
        }
        same(m.coefficients("eq_xfeq", c), article, but=("af_param", "sigmav"))


def test_eq_59_market_of_a_good():
    m = linear("supply", "ordinary")
    for c in m.cells("r", "i"):
        r, i = c.values()
        home, abroad = m.value("xds", r, i), m.value("xet", r, i)
        article = {
            ("xs", r, i): -1,
            ("xds", r, i): home / (home + abroad),
            ("xet", r, i): abroad / (home + abroad),
        }
        same(m.coefficients("eq_xseq", c), article)
        for equation, price in (("eq_xds", "pd"), ("eq_xet", "pet")):  # one price, pds
            article = {(price, r, i): -1, ("ps", r, i): 1}
            same(m.coefficients(equation, c), article)


@pytest.mark.parametrize("equation", ["eq_xft", "eq_pfteq"])
def test_eq_68_market_of_a_mobile_factor(equation):
    m = linear("factors", "ordinary")
    for c in m.cells("r", "f"):
        r, f = c.values()
        uses = {
            a: m.value("xf", r, f, a) / m.value("xscale", r, a)
            for a in m.block.params.sets.a
        }
        article = {("xft", r, f): -1} | {
            ("xf", r, f, a): x / sum(uses.values()) for a, x in uses.items()
        }
        same(m.coefficients(equation, c), article, but=("xscale",))


def test_eq_69_price_of_a_mobile_factor():
    m = linear("factors", "ordinary")
    for c in m.cells("r", "f", "a"):
        r, f, a = c.values()
        article = {("pfy", r, f, a): -1, ("pft", r, f): 1}
        same(m.coefficients("eq_pfeq", c), article)


def test_eq_70_allocation_of_a_sluggish_factor():
    m = linear("factors", "sluggish")
    for c in m.cells("r", "f", "a"):
        r, f, a = c.values()
        etrae = m.value("etrae", r, f)
        assert etrae < 0
        # qes = qe - ETRAE (pes - pe), with qes on the right and pes = pf (1 - kappaf)
        article = {
            ("xf", r, f, a): 1,
            ("xft", r, f): -1,
            ("pf", r, f, a): etrae,
            ("pft", r, f): -etrae,
        }
        but = ("gf_share", "xscale", "etrae", "kappaf")
        same(m.coefficients("eq_pfeq", c), article, but)


def test_eq_71_price_of_a_sluggish_factor():
    m = linear("factors", "sluggish")
    for c in m.cells("r", "f"):
        r, f = c.values()
        etrae = m.value("etrae", r, f)
        price = m.side(m.forms["eq_pfteq"].rhs, c)
        income = {}  # pes qes, with qes of eq. 70 in levels
        for a in m.block.params.sets.a:
            pes = m.value("pfy", r, f, a)
            share = m.value("gf_share", r, f, a)
            income[a] = pes * share * (pes / price) ** -etrae
        total = sum(income.values())
        article = {("pft", r, f): -1} | {
            ("pfy", r, f, a): x / total for a, x in income.items()
        }
        found = m.coefficients("eq_pfteq", c, given={("pft", r, f): price})
        same(found, article, but=("gf_share", "etrae"))


def test_eq_73_a_specific_factor_is_fixed():
    """In the article its supply does not answer to the price: ``etaff`` is 0."""
    m = linear("factors", "specific")
    for c in m.cells("r", "f", "a"):
        r, f, a = c.values()
        found = m.coefficients("eq_pfeq", c, given={("etaff", r, f, a): 0.0})
        article = {("xf", r, f, a): -1, ("pfy", r, f, a): 0, ("pabs", r): 0}
        same(found, article, but=("gf_share", "xscale", "etaff"))


def test_eqs_74_and_75_taxes_of_a_factor():
    """The article has the powers of the taxes: TFE = 1 + fctts + fcttx and
    TINC = 1 / (1 - kappaf)."""
    m = linear("factors", "ordinary")
    for c in m.cells("r", "f", "a"):
        r, f, a = c.values()
        subsidy, tax, income = (
            m.value(n, r, f, a) for n in ("fctts", "fcttx", "kappaf")
        )
        power = 1 + subsidy + tax
        article = {
            ("pfa", r, f, a): -1,
            ("pf", r, f, a): 1,
            ("fctts", r, f, a): subsidy / power,
            ("fcttx", r, f, a): tax / power,
        }
        same(m.coefficients("eq_pfaeq", c), article)
        article = {
            ("pfy", r, f, a): -1,
            ("pf", r, f, a): 1,
            ("kappaf", r, f, a): -income / (1 - income),
        }
        same(m.coefficients("eq_pfyeq", c), article)


def test_capital_follows_its_services():
    """E_kb of the TABLO code; the article gives it no number."""
    m = linear("factors", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        services = {f: m.value("xft", r, f) for f in m.sets["cap"]}
        total = sum(services.values())
        article = {("kstock", r): -1} | {
            ("xft", r, f): x / total for f, x in services.items()
        }
        same(m.coefficients("eq_kstock", c), article, but=("aft0", "vkb"))


def index_of(m, equation, cell, prices):
    """A Fisher index from the formulas of its sums, with the base quantities."""

    def look(name, labels):
        if name.startswith(("mfr_", "mfw_")):
            return evaluate(m.forms[f"eq_{name}"].rhs, cell, look, m.sets)
        if name.startswith("mqfact"):  # the sum of base prices and base quantities
            form = m.forms[f"eq_mf{name[6]}_bs"]
            return evaluate(form.rhs, cell, base, m.sets)
        if name == "pf":
            return prices.get(labels, 1.0) * m.value("pf0", *labels)
        return base(name, labels)

    def base(name, labels):
        return m.value({"pf": "pf0", "xf": "xf0"}.get(name, name), *labels)

    return evaluate(m.forms[equation].rhs, cell, look, m.sets)


@pytest.mark.parametrize(("equation", "over"), [("eq_pfact", "r"), ("eq_pwfact", "")])
def test_eq_97_price_index_of_factors(equation, over):
    """The same weights at the base: the income of each factor, at basic prices. Away from
    it the article keeps them fixed, its code updates them, and this is a Fisher index."""
    m = linear("closure", "ordinary")
    for c in m.cells(*over):
        income = {
            (r, f, a): m.value("pf0", r, f, a)
            * m.value("xf0", r, f, a)
            / m.value("xscale", r, a)
            for r, f, a in (x.values() for x in m.cells("r", "f", "a"))
            if r == c.get("r", r)
        }
        for key, value in income.items():
            up, down = (
                math.log(index_of(m, equation, c, {key: x}))
                for x in (1 + STEP, 1 - STEP)
            )
            found = (up - down) / (math.log1p(STEP) - math.log1p(-STEP))
            assert found == pytest.approx(value / sum(income.values()), abs=1e-8)


def test_a_wrong_sign_is_caught():
    m = linear("factors", "ordinary")
    c = next(iter(m.cells("r", "f", "a")))
    found = m.coefficients("eq_pfeq", c)
    with pytest.raises(AssertionError):
        same({k: -v for k, v in found.items()}, found)

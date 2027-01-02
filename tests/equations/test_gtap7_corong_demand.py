"""Demand, utility, saving and investment, against Corong et al. (2017) in percentage
changes: equations 22, 25 to 32, 36 to 38, 42, 43, 76 to 80 and 82 to 85."""

import math

import pytest

from tests.equations.test_gtap7_corong import STEP, linear, same

Levels = dict[tuple[str, ...], float]  # by name and labels


def slope(f, *args):
    """d ln f / d ln of the number that ``f`` multiplies by its last argument."""
    up, down = (math.log(f(*args, x)) for x in (1 + STEP, 1 - STEP))
    return (up - down) / (math.log1p(STEP) - math.log1p(-STEP))


class Household:
    """The private demand of one region: utility solves eq_uh, and the demands follow."""

    def __init__(self, r):
        self.m, self.r = linear("demand", "ordinary"), r
        self.goods = list(self.m.block.params.sets.i)

    def given(self, moved=None, by=1.0):
        """The levels when ``moved`` is multiplied by ``by``."""
        m, r = self.m, self.r
        out: Levels = {("yc", r): m.value("yc", r), ("pop", r): m.value("pop", r)}
        out |= {("pa", r, i, "hhd"): m.value("pa", r, i, "hhd") for i in self.goods}
        if moved:
            out[moved] *= by
        low, high = -40.0, 40.0  # ln of the utility: the sum of eq_uh grows with it
        form = m.forms["eq_uh"]
        for _ in range(200):
            middle = (low + high) / 2
            out["uh", r] = math.exp(middle)
            if m.side(form.lhs, {"r": r}, out) < m.side(form.rhs, {"r": r}, out):
                low = middle
            else:
                high = middle
        for i in self.goods:
            out["zcons", r, i] = self._right("eq_zcons", i, out)
        total = sum(out["zcons", r, i] for i in self.goods)
        for i in self.goods:
            out["xcshr", r, i] = out["zcons", r, i] / total
            left = m.side(m.forms["eq_xcshr"].lhs, {"r": r, "i": i}, out)
            assert left == pytest.approx(out["zcons", r, i])
            out["xc", r, i] = self._right("eq_xc", i, out) / out["pa", r, i, "hhd"]
        return out

    def _right(self, equation, i, given):
        return self.m.side(self.m.forms[equation].rhs, {"r": self.r, "i": i}, given)

    def response(self, of, to):
        return slope(lambda x: self.given(to, x)[of])


@pytest.fixture(params=["USA", "ROW"], scope="module")
def household(request):
    return Household(request.param)


def test_eqs_26_to_29_private_demand(household):
    """The elasticities of the CDE. SUBPAR is ``bh`` and INCPAR is ``eh``."""
    m, r, goods = household.m, household.r, household.goods
    base = household.given()
    share = {i: base["xcshr", r, i] for i in goods}
    alpha = {i: 1 - m.value("bh", r, i) for i in goods}
    expansion = {i: m.value("eh", r, i) for i in goods}
    mean = sum(share[i] * alpha[i] for i in goods)
    total = sum(share[i] * expansion[i] for i in goods)
    both = sum(share[i] * expansion[i] * alpha[i] for i in goods)
    for c in goods:
        income = (expansion[c] * (1 - alpha[c]) + both) / total + alpha[c] - mean
        assert household.response(("xc", r, c), ("yc", r)) == pytest.approx(
            income, abs=1e-7
        )
        people = household.response(("xc", r, c), ("pop", r))
        assert people == pytest.approx(1 - income, abs=1e-7)
        for k in goods:
            allen = alpha[c] + alpha[k] - mean - (alpha[c] / share[c] if c == k else 0)
            price = household.response(("xc", r, c), ("pa", r, k, "hhd"))
            assert price == pytest.approx(share[k] * (allen - income), abs=1e-7)


def test_eq_32_private_utility(household):
    """yp - pop = ppriv + UELASPRIV up, with ppriv of eq. 31."""
    m, r, goods = household.m, household.r, household.goods
    base = household.given()
    elasticity = sum(base["xcshr", r, i] * m.value("eh", r, i) for i in goods)
    article = {("yc", r): 1, ("pop", r): -1} | {
        ("pa", r, i, "hhd"): -base["xcshr", r, i] for i in goods
    }
    for name, coefficient in article.items():
        found = household.response(("uh", r), name)
        assert found == pytest.approx(coefficient / elasticity, abs=1e-7)


def test_eq_30_elasticity_of_private_expenditure():
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        part = {
            i: m.value("xcshr", r, i) * m.value("eh", r, i)
            for i in m.block.params.sets.i
        }
        article = {("phip", r): -1} | {
            ("xcshr", r, i): x / sum(part.values()) for i, x in part.items()
        }
        same(m.coefficients("eq_phip", c), article, but=("eh",))


def test_eq_31_price_of_private_consumption():
    """The same weights at the base, where each price is 1; away from it the article
    accumulates the changes, and this is the mean of the prices."""
    m = linear("demand", "ordinary")
    goods = m.block.params.sets.i
    for c in m.cells("r"):
        r = c["r"]
        found = m.coefficients(
            "eq_pcons", c, given={("pa", r, i, "hhd"): 1.0 for i in goods}
        )
        total = sum(m.value("xcshr", r, i) for i in goods)
        article = {("pcons", r): -1} | {
            ("pa", r, i, "hhd"): m.value("xcshr", r, i) / total for i in goods
        }
        same(found, article, but=("xcshr",))


@pytest.mark.parametrize(
    ("demand", "volume", "price", "agent", "sigma"),
    [
        (
            "eq_xg",
            "xg_agg",
            "pg",
            "gov",
            "esubg",
        ),  # qga = yg - pgov - ESUBG (pga - pgov)
        ("eq_xi", "xiagg", "pi", "inv", "esubi"),  # qia = qinv, with ESUBI = 0
    ],
)
def test_eqs_36_and_42_demand_of_government_and_investment(
    demand, volume, price, agent, sigma
):
    m = linear("demand", "ordinary")
    for c in m.cells("r", "i"):
        r, i = c.values()
        for value in (m.value(sigma, r), 0.0):
            article = {
                (demand[3:], r, i): -1,
                (volume, r): 1,
                (price, r): value,
                ("pa", r, i, agent): -value,
            }
            found = m.coefficients(demand, c, given={(sigma, r): value})
            same(found, article, but=("g_share", "i_share", sigma))


@pytest.mark.parametrize("case", ["ordinary", "unit"])
@pytest.mark.parametrize(
    ("equation", "price", "agent", "share", "sigma", "scale"),
    [
        ("eq_pg", "pg", "gov", "g_share", "esubg", ()),
        ("eq_pi", "pi", "inv", "i_share", "esubi", ("axi",)),
    ],
)
def test_eqs_37_and_43_price_of_government_and_investment(
    equation, price, agent, share, sigma, scale, case
):
    m = linear("demand", case)
    goods = m.block.params.sets.i
    form = m.forms[equation]
    for c in m.cells("r"):
        r = c["r"]
        s = m.value(sigma, r)

        def level(given, c=c, r=r, s=s):
            """The price that solves the equation."""
            if s == 1.0:
                with_price = {**given, (price, r): 1.0}
                left = m.side(form.lhs, c, with_price)
                return math.exp(m.side(form.rhs, c, with_price) - left)
            scales = math.prod(m.value(n, r) for n in scale)
            return m.side(form.rhs, c, given) ** (1 / (1 - s)) / scales

        prices = {("pa", r, i, agent): m.value("pa", r, i, agent) for i in goods}
        with m.block.named():  # the weights of the Cobb-Douglas index
            m.block.describe(equation, m.model, c)
        now = level(prices)
        spent = {  # the value of each demand, of eqs. 36 and 42
            k: m.value(share, r, k[2]) * p * (now / p) ** s for k, p in prices.items()
        }
        for k in prices:
            found = slope(lambda k, x: level({**prices, k: prices[k] * x}), k)
            assert found == pytest.approx(spent[k] / sum(spent.values()), abs=1e-7)


def test_eq_38_utility_of_government():
    """yg - pop = pgov + ug, and yg - pgov is the volume."""
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        article = {("ug", r): -1, ("xg_agg", r): 1, ("pop", r): -1}
        same(m.coefficients("eq_ug", c), article, but=("aug",))
        article = {("pg", r): -1, ("xg_agg", r): -1, ("yg", r): 1}
        same(m.coefficients("eq_xg_agg", c), article)


def test_eqs_22_and_23_elasticity_of_regional_expenditure():
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        part = {
            "betap": m.value("betap", r) / m.value("phip", r),
            "betag": m.value("betag", r),
            "betas": m.value("betas", r),
        }
        share = {n: x / sum(part.values()) for n, x in part.items()}  # XSHRPRIV, ...
        found = m.coefficients("eq_phi", c)
        article = {("phi", r): -1, ("phip", r): share["betap"]}
        article |= {(n, r): -x for n, x in share.items()}
        assert found == pytest.approx(article, abs=1e-8)


def test_eq_25_utility_of_the_region():
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        parts = (("betap", "uh"), ("betag", "ug"), ("betas", "us"))
        article = {("u", r): -1, ("au", r): 1}
        for weight, utility in parts:
            article[utility, r] = m.value(weight, r)
            article[weight, r] = m.value(weight, r) * math.log(m.value(utility, r))
        same(m.coefficients("eq_u", c), article)


def test_utility_of_saving():
    """UTILSAVE follows qsave - pop, and the value of saving is psave + qsave."""
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        article = {("us", r): -1, ("rsav", r): 1, ("psave", r): -1, ("pop", r): -1}
        same(m.coefficients("eq_us", c), article, but=("aus",))


def net(m, r):
    """(gross investment, depreciation, net investment), in volume."""
    gross, lost = m.value("xiagg", r), m.value("depr", r) * m.value("kstock", r)
    return gross, lost, gross - lost


def test_eq_76_capital_at_the_end():
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        gross, lost, _ = net(m, r)
        ratio = gross / (m.value("kstock", r) - lost + gross)  # INVKERATIO
        article = {("kapEnd", r): -1, ("xiagg", r): ratio, ("kstock", r): 1 - ratio}
        same(m.coefficients("eq_kapEnd", c), article, but=("depr",))


def test_eq_77_rental_of_capital():
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        income = {
            (f, a): (1 - m.value("kappaf", r, f, a))
            * m.value("pf", r, f, a)
            * m.value("xf", r, f, a)
            / m.value("xscale", r, a)
            for f in m.sets["cap"]
            for a in m.block.params.sets.a
        }
        article: Levels = {("arent", r): -1, ("kstock", r): -1}
        for (f, a), x in income.items():
            part, tax = x / sum(income.values()), m.value("kappaf", r, f, a)
            article["pf", r, f, a] = article["xf", r, f, a] = part
            article["kappaf", r, f, a] = -part * tax / (1 - tax)
        same(m.coefficients("eq_arent", c), article, but=("xscale",))


def test_eqs_78_and_79_returns_to_capital():
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        r = c["r"]
        gross = m.value("arent", r) / m.value("pi", r)
        given = {("fdepr", r): gross / 4}  # below the gross return, as in any data
        ratio = gross / (gross - gross / 4)  # GRNETRATIO
        article = {("rorc", r): -1, ("arent", r): ratio, ("pi", r): -ratio}
        same(m.coefficients("eq_rorc", c, given), article, but=("fdepr",))
        flex = m.value("rorflex", r)
        article = {
            ("rore", r): -1,
            ("rorc", r): 1,
            ("kapEnd", r): -flex,
            ("kstock", r): flex,
        }
        same(m.coefficients("eq_rore", c), article, but=("rorflex",))


def test_eq_80_equal_returns():
    """RORDELTA = 1: the returns change by the same percentage."""
    m = linear("demand", "ordinary")
    for c in m.cells("r"):
        article = {("rore", c["r"]): -1, ("rorg",): 1}
        same(m.coefficients("eq_savf", c), article, but=("risk",))


def test_eqs_82_to_84_fixed_shares_of_investment():
    """RORDELTA = 0."""
    m = linear("demand", "ordinary", "capShrFix")
    regions = m.block.params.sets.r
    # net investment above 0 in each region, as in the data
    given = {("xiagg", r): 2 * net(m, r)[1] for r in regions}
    volume = {r: net(m, r)[1] for r in regions}
    c = {"r": next(r for r in regions if r != m.block.residual)}
    found = m.coefficients("eq_savf", c, given)
    article = {("xiagg", c["r"]): -2, ("kstock", c["r"]): 1, ("xigbl",): 1}
    same(found, article, but=("depr", "chiInv"))

    total = sum(volume.values())
    article: Levels = {("xigbl",): -1}
    for r, x in volume.items():
        article["xiagg", r], article["kstock", r] = 2 * x / total, -x / total
    same(m.coefficients("eq_xigbl", {}, given), article, but=("depr",))

    # eq. 84: the mean of the returns, with the value of net investment as weights
    value = {r: m.value("pi", r) * x for r, x in volume.items()}
    earned = {r: m.value("rore", r) * x for r, x in value.items()}
    found = m.coefficients("eq_rorg", {}, given)
    for r in regions:
        assert found["rore", r] == pytest.approx(earned[r] / sum(earned.values()))


def test_eq_85_price_of_saving():
    """psave = pinv + the sum of (NETINV - SAVE) / GLOBINV pinv, at the base prices."""
    m = linear("demand", "ordinary")
    regions = m.block.params.sets.r
    for c in m.cells("r"):
        article = {("psave", c["r"]): -1, ("pi", c["r"]): 1, ("chiSave",): 1}
        same(m.coefficients("eq_psave", c), article)
    invested, saved = (
        {r: m.value(n, r) for r in regions} for n in ("invwgt", "savwgt")
    )
    found = m.coefficients("eq_chisave", {}, {("pi", r): 1.0 for r in regions})
    article = {("chiSave",): -1} | {
        ("pi", r): invested[r] / sum(invested.values()) - saved[r] / sum(saved.values())
        for r in regions
    }
    same(found, article, but=("invwgt", "savwgt"))


def test_world_price_of_net_investment():
    """E_pcgdswld: the weights are the value of net investment."""
    m = linear("demand", "ordinary")
    regions = m.block.params.sets.r
    given = {("xiagg", r): 2 * net(m, r)[1] for r in regions}
    value = {r: m.value("pi", r) * net(m, r)[1] for r in regions}
    found = m.coefficients("eq_pigbl", {}, given)
    assert found["pigbl",] == pytest.approx(-1)
    for r in regions:
        assert found["pi", r] == pytest.approx(value[r] / sum(value.values()))

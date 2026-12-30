"""MANAGE's loanable funds, public debt and the interest rate (design, group G).

``ManageFunds`` writes (``data/manage/gams/inc/model.inc``):

- ``e_FundT`` (:1950), the domestic funds (household and enterprise saving);
  ``e_FundP`` (:1956), what is left for private investment after
  ``FundG``; ``e_FundPriceD`` (:1961), the dual price of an additive CET
  between government bonds (``interest``) and capital (``rore``), both
  relative to their 2014 levels; ``e_FundG`` (:1970), the CET share of
  bonds, with GAMS's ``-1e-8`` offset; ``e_FundPrice`` (:1979), the funds'
  exhaustion;
- ``e_FundF`` (:2066), foreign lending, ``1e-12 + p_gammaFundF·(interest·
  risk premium)^sigma·pgdpmp·(1 + ncpVUpow(0, -(sigmoid((debtGDP - 0.5)·4) -
  0.5)·2, 1e-7))·rgdpmp/rgdpmp.l(t0)``;
- ``e_interest`` (:2076): new borrowing is the deficit,
  ``debtNewT = -ncpVUpow(-1e-6, govBalance, max(1e-7, 1e-7·|ygov.l(t-1)|))``;
- ``e_debtNew`` (:2085), ``e_DebtStk`` (:2099), ``e_DebtStkT`` (:2106),
  ``e_debtGDP`` (:2111), ``e_debtPay`` (:2116), ``e_debtInterest`` (:2122),
  ``e_debtPrincipal`` (:2129), ``e_avgDebtInt`` (:2135) and ``e_debtNewT``
  (:2146). ``e_debtPay``, ``e_debtInterest`` and ``e_debtPrincipal`` exist where
  their variable is free (``.range ne 0``).

The lags are fixed variables at last year's level (``<var>_lag``):
``DebtStk.l(t-1)`` (GAMS reads the level, not the variable, because 2014 is not
in ``tNext``; ``calibration`` checks it), the history of new debt, interest,
risk premium and repayment ratio in ``e_avgDebtInt``, and ``ygov.l(t-1)`` in ``e_interest``'s smoothing.

``e_avgDebtInt`` averages over every past year. Last year's term (age 1; its
``max(0, .)`` is the identity, checked) is written out; the years before it are
numbers by then, so they enter as two fixed sums, ``debtWeight_past`` and
``debtWeightedInt_past`` (``debt_weight``), which ``steps.advance_year`` fills and
which are 0 in the first solve. A weight falls with the age of the debt and
reaches 0 after ``1/rDebtStk`` years, whatever is left of the stock: Ghana's
2014 foreign debt drops out of the average in 2029.

The e_FundF mystery. At the 2014 levels GAMS's own 2015 row e_FundF is 1.0
(every other non-driver row holds to 1e-8). ``p_gammaFundF`` is assigned only at
t0 (``inc/cal/inical.inc:1751``); its assignment over ``ttCal``
(``inc/cal/reBench.inc:99-103``) is commented out (``$ontext``), and
``inc/solve/iterloop.inc:633`` reassigns it over ``tt`` only in the benchmark
branch (the ``else`` of :581-644), not in the Baseline task. So
``p_gammaFundF(2015)`` = 0 and the 2015 row is ``FundF = 1e-12``: no new foreign
lending in 2015 (CONVERT: ``0.00835·FundF = 8.35e-15``), where the 2014 level
is 119.748, so the scaled row is (119.748 - 1e-12)/119.748 = 1.0. The reference
decides (ADR-0008): the block reads ``p_gammaFundF`` at the solve year, as the
row does (``calibration.SOLVE_YEAR_PARAMETERS``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import _add, declare, declare_lag
from equilibria.templates.manage.calibration import DEBT_HISTORY
from equilibria.templates.manage.intrinsics import ncp_vu_pow_expr, sigmoid_expr

FUNDS_FAMILIES: tuple[str, ...] = (
    "e_FundT", "e_FundP", "e_FundPriceD", "e_FundG", "e_FundPrice", "e_FundF",
    "e_interest", "e_debtNew", "e_DebtStk", "e_DebtStkT", "e_debtGDP",
    "e_debtPay", "e_debtInterest", "e_debtPrincipal", "e_avgDebtInt", "e_debtNewT",
)  # fmt: skip

# GAMS's domains of the variables ManageFunds declares (model.inc:310-334)
FUNDS_VARIABLES: dict[str, tuple[str, ...]] = {
    "FundT": (), "FundP": (), "FundG": (), "FundF": (), "FundPrice": (),
    "FundPriceD": (), "interest": (), "debtNew": ("inst",), "debtStk": ("inst",),
    "debtStkT": (), "debtGDP": (), "debtPay": ("inst",), "debtInterest": ("inst",),
    "debtPrincipal": ("inst",), "avgDebtInt": ("inst",), "debtNewT": (),
    "chiFundG": (), "riskPrem": ("inst",), "rDebtStk": ("inst",), "rDebtStkT": (),
}  # fmt: skip

FUNDS_LAGS: dict[str, tuple[str, ...]] = {
    "debtStk": ("inst",), "debtNew": ("inst",), "interest": (),
    "riskPrem": ("inst",), "rDebtStk": ("inst",), "ygov": (),
}  # fmt: skip

# the constants of the rows (model.inc:1972, 2068-2070, 2079, 2138)
FUNDG_OFFSET, FUNDF_FLOOR, DEBT_KINK, DEBT_SLOPE, FUNDF_MU = 1e-8, 1e-12, 0.5, 4, 1e-7
BALANCE_FLOOR, INTEREST_MU, WEIGHT_FLOOR = -1e-6, 1e-7, 1e-10


def debt_weight(new: float, repaid: float, age: int) -> float:
    """The weight in ``e_avgDebtInt`` of the debt issued ``age`` years ago
    (model.inc:2139): ``max(0, (debtNew + 1e-10)·(1 - rDebtStk·age))``."""
    return max(0.0, (new + WEIGHT_FLOOR) * (1 - repaid * age))


class ManageFunds(LevelBlock):
    """Loanable funds, the interest rate and public debt."""

    name: str = Field(default="ManageFunds")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["h", "entr", "inst"]
        self.uses = [
            "savh",
            "savEntr",
            "pgdpmp",
            "rore",
            "rgdpmp",
            "gdpmp",
            "govBalance",
        ]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        n = len(el["inst"])
        for var, dom in FUNDS_VARIABLES.items():
            declare(self, variables, var, dom, (n,) if dom else ())
        for var, dom in FUNDS_LAGS.items():
            declare_lag(self, variables, var, dom, (n,) if dom else ())
        for var in DEBT_HISTORY:
            start = np.asarray(self.start[var], dtype=float)
            _add(variables, var, ("inst",), start, start, start)
        for name in ("p_aFundG", "p_omegaFund", "p_sigmaFInt", "p_gammaFundF"):
            self.param(parameters, name, ())
        for name in ("interest_t0", "rore_t0", "rgdpmp_t0"):
            self.param(parameters, name, ())
        self.param(parameters, "p_chiDebtNew", ("inst",))

        def members(name: str) -> list[str]:
            return [el["inst"][k] for k in np.nonzero(self.value(name))[0]]

        instfd, instf, instd = members("instfd"), members("instf"), members("instd")
        chi_new = dict(zip(el["inst"], self.value("p_chiDebtNew"), strict=True))
        free = {
            v: dict(zip(el["inst"], self.value(f"{v}_free"), strict=True))
            for v in ("debtPay", "debtInterest", "debtPrincipal")
        }
        new_lag = dict(zip(el["inst"], self.start["debtNew_lag"], strict=True))
        rate_lag = dict(zip(el["inst"], self.start["rDebtStk_lag"], strict=True))

        def weight(m: Any, i: str) -> Any:
            """``max(0, (debtNew + 1e-10)·(1 - rDebtStk·(t.pos - t1.pos)))`` at
            last year (age 1): ``calibration`` checks it is positive."""
            return (m.debtNew_lag[i] + WEIGHT_FLOOR) * (1 - m.rDebtStk_lag[i] * 1)

        def fundt(m: Any, idx: tuple[str, ...]) -> Any:
            return m.FundT == sum(m.savh[h] for h in el["h"]) + sum(
                m.savEntr[e] for e in el["entr"]
            )

        def fundp(m: Any, idx: tuple[str, ...]) -> Any:
            return m.FundP == m.FundT - m.FundG

        def share(m: Any) -> Any:
            return m.p_aFundG * m.chiFundG

        def fundpriced(m: Any, idx: tuple[str, ...]) -> Any:
            om = m.p_omegaFund
            return m.FundPriceD == (
                share(m) * (m.interest * m.pgdpmp / m.interest_t0) ** om
                + (1 - share(m)) * (m.rore * m.pgdpmp / m.rore_t0) ** om
            ) ** (1 / om)

        def fundg(m: Any, idx: tuple[str, ...]) -> Any:
            return m.FundG == m.FundT * (
                -FUNDG_OFFSET
                + share(m)
                * (m.interest * m.pgdpmp / (m.FundPriceD * m.interest_t0))
                ** m.p_omegaFund
            )

        def fundprice(m: Any, idx: tuple[str, ...]) -> Any:
            return m.FundPrice * m.FundT == m.FundG * (
                m.interest / m.interest_t0
            ) + m.FundP * (m.rore / m.rore_t0)

        def fundf(m: Any, idx: tuple[str, ...]) -> Any:
            kink = -(sigmoid_expr((m.debtGDP - DEBT_KINK) * DEBT_SLOPE) - 0.5) * 2
            return (
                m.FundF
                == FUNDF_FLOOR
                + m.p_gammaFundF
                * (m.interest * sum(m.riskPrem[i] for i in instf)) ** m.p_sigmaFInt
                * m.pgdpmp
                * (1 + ncp_vu_pow_expr(0, kink, FUNDF_MU))
                * m.rgdpmp
                / m.rgdpmp_t0
            )

        def interest(m: Any, idx: tuple[str, ...]) -> Any:
            size = abs(m.ygov_lag)
            mu = pyo.Expr_if(IF=size >= 1, THEN=INTEREST_MU * size, ELSE=INTEREST_MU)
            return m.debtNewT == -ncp_vu_pow_expr(BALANCE_FLOOR, m.govBalance, mu)

        def debtnew(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if chi_new[i] == 0:
                return None
            rhs = (m.FundG * m.p_chiDebtNew[i] if i in instd else 0) + (
                m.FundF if i in instf else 0
            )
            # minus form: Pyomo writes `v == w` of two variables as w - v
            return m.debtNew[i] - rhs == 0

        def debtstk(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in instfd:
                return None
            return m.debtStk[i] == m.debtStk_lag[i] - m.debtPrincipal[i] + m.debtNew[i]

        def debtstkt(m: Any, idx: tuple[str, ...]) -> Any:
            return m.debtStkT == sum(m.debtStk[i] for i in instfd)

        def debtgdp(m: Any, idx: tuple[str, ...]) -> Any:
            return m.debtGDP == m.debtStkT / m.gdpmp

        def debtpay(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in instfd or free["debtPay"][i] == 0:
                return None
            return m.debtPay[i] == m.debtInterest[i] + m.debtPrincipal[i]

        def debtinterest(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in instfd or free["debtInterest"][i] == 0:
                return None
            return m.debtInterest[i] == (
                (m.debtStk[i] - m.debtNew[i]) * m.avgDebtInt[i] / 100
            )

        def debtprincipal(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in instfd or free["debtPrincipal"][i] == 0:
                return None
            return m.debtPrincipal[i] == m.rDebtStkT * m.rDebtStk[i] * m.debtStk_lag[i]

        def avgdebtint(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            # the $ condition reads the levels (model.inc:2135-2136)
            if i not in instfd or (new_lag[i] + WEIGHT_FLOOR) * (1 - rate_lag[i]) <= 0:
                return None
            w = weight(m, i)
            return m.avgDebtInt[i] == (
                w * m.interest_lag * m.riskPrem_lag[i] + m.debtWeightedInt_past[i]
            ) / (w + m.debtWeight_past[i])

        def debtnewt(m: Any, idx: tuple[str, ...]) -> Any:
            return m.debtNewT == sum(m.debtNew[i] for i in instfd if chi_new[i] != 0)

        inst = ("inst",)
        return [
            eq("e_FundT", (), fundt),
            eq("e_FundP", (), fundp),
            eq("e_FundPriceD", (), fundpriced),
            eq("e_FundG", (), fundg),
            eq("e_FundPrice", (), fundprice),
            eq("e_FundF", (), fundf),
            eq("e_interest", (), interest),
            eq("e_debtNew", inst, debtnew),
            eq("e_DebtStk", inst, debtstk),
            eq("e_DebtStkT", (), debtstkt),
            eq("e_debtGDP", (), debtgdp),
            eq("e_debtPay", inst, debtpay),
            eq("e_debtInterest", inst, debtinterest),
            eq("e_debtPrincipal", inst, debtprincipal),
            eq("e_avgDebtInt", inst, avgdebtint),
            eq("e_debtNewT", (), debtnewt),
        ]

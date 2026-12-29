"""Where a solve that did not converge is stuck, and what the message says (MAR-370)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from equilibria.family.why_stalled import Stuck, explain, locate

REGIONS, GOODS = ("NPL", "ROW"), ("gas", "food", "steel")
COLS = [
    *(f"{v}[{r},{c},shock]" for v in ("xp", "pd", "xa", "xs", "pmt")
      for r in REGIONS for c in GOODS),
    *(f"regy[{r},shock]" for r in REGIONS),
    "walras[shock]",
]  # fmt: skip


def _locate(moves: Any, *, step: Any = None, **over: Any) -> Stuck:
    n = len(COLS)
    given: dict[str, Any] = {
        "x": np.ones(n),
        "x0": np.ones(n),
        "f": np.zeros(n),
        "lb": np.zeros(n),
    }
    given.update(over)
    step = np.array([moves(c) for c in COLS]) if step is None else step
    return locate(step, row_names=[f"eq_{c}" for c in COLS], col_names=COLS,
                  regions=REGIONS, commodities=GOODS, **given)  # fmt: skip


def test_a_country_that_moves_as_a_whole_is_named():
    stuck = _locate(lambda c: 5.0 if "NPL" in c else 1e-3)
    assert (stuck.kind, stuck.regions) == ("economy", ("NPL",))


def test_one_commodity_that_moves_alone_is_named_with_its_countries():
    stuck = _locate(lambda c: (6.0 if "NPL" in c else 2.0) if "gas" in c else 1e-3)
    assert (stuck.kind, stuck.commodity) == ("market", "gas")
    assert stuck.regions == ("NPL", "ROW")


def test_the_step_counts_for_the_size_of_the_cell():
    """A large cell moves more in absolute terms and less for its size."""
    x0 = np.array([1e4 if "ROW" in c else 1.0 for c in COLS])
    stuck = _locate(lambda c: 100.0 if "ROW" in c else 5.0, x0=x0, x=x0)
    assert stuck.regions == ("NPL",)


@pytest.mark.parametrize("step", ["alike", "none", "nan"])
def test_a_step_that_says_nothing_is_unknown_and_names_the_worst_row(step):
    f = np.zeros(len(COLS))
    f[4] = -0.3
    if step == "none":
        got = locate(None, np.ones(len(COLS)), np.ones(len(COLS)), f,
                     np.zeros(len(COLS)), COLS, COLS, REGIONS, GOODS)  # fmt: skip
        assert got.kind == "unknown" and got.row == COLS[4]
        return
    value = 1.0 if step == "alike" else np.nan
    got = _locate(None, step=np.full(len(COLS), value), f=f)
    assert got.kind == "unknown"
    assert got.row == f"eq_{COLS[4]}" and got.off == pytest.approx(0.3)


def test_a_price_stopped_at_its_floor_is_listed():
    lb, x = np.zeros(len(COLS)), np.ones(len(COLS))
    lb[1], x[1] = 1e-3, 1e-3
    assert _locate(lambda c: 1.0, lb=lb, x=x).floors == (COLS[1],)


def _params(sales: float = 5e-6) -> Any:
    goods = {(r, c): 0.1 for r in REGIONS for c in GOODS}
    flows = {f"v{s}{u}p": goods for s in "dm" for u in "pgi"}
    return SimpleNamespace(
        sets=SimpleNamespace(i=GOODS),
        elasticities=SimpleNamespace(esubm={(r, "gas"): 34.4 for r in REGIONS}),
        benchmark=SimpleNamespace(
            **flows,
            save={"NPL": 0.0, "ROW": 0.6},
            vdep={"NPL": 0.0, "ROW": 0.0},
            makb={("NPL", "gas", "gas"): sales, ("ROW", "gas", "gas"): 1.0},
        ),
    )


def test_capfix_is_only_offered_when_foreign_saving_moves():
    stuck = Stuck("economy", ("NPL",), row="eq_x", off=0.01)
    flex, fix = (explain(stuck, _params(), f) for f in ("capFlex", "capFix"))
    assert "whole economy of NPL" in flex and "whole economy of NPL" in fix
    assert "savf_flag='capFix'" in flex and "another assumption" in flex
    assert "savf_flag" not in fix
    assert "foreign saving pays 33% of its spending" in flex
    assert "eq_x, by 1.0e-02" in flex


@pytest.mark.parametrize(("sales", "tiny"), [(2.6e-11, True), (5e-6, False)])
def test_drop_below_is_only_offered_for_a_tiny_activity(sales, tiny):
    text = explain(Stuck("market", REGIONS, "gas"), _params(sales), "capFlex")
    assert "gas, most of all in NPL, ROW" in text and "34.4" in text
    assert ("drop_below=0.1" in text) is tiny
    assert ("gas in NPL, sells only 26 dollars" in text) is tiny
    assert "savf_flag" not in text


def test_an_unknown_place_says_so():
    text = explain(Stuck("unknown", row="eq_x", off=2.0), _params(), "capFlex")
    assert "do not say where" in text and "eq_x" in text

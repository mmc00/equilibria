"""SIMPLE's calibration: base prices 1, shares of the HAR values (design,
"Calibration")."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.templates.horridge_simple.calibration import calibrate, leaf
from equilibria.templates.horridge_simple.data import DATASETS, load_simple


@pytest.fixture(scope="module", params=DATASETS)
def cal(request):  # noqa: ANN001, ANN201
    return calibrate(load_simple(request.param))


def test_sets(cal) -> None:  # noqa: ANN001
    s = cal.sets
    assert s["LOCUSR"] == (*s["IND"], "Hou", "Gov", "Inv")
    assert s["NODE"][:4] == ("out", "va", "Capital", "Labor")
    assert s["NODE"][4:] == s["COM"]
    assert s["CS"] == tuple(leaf(c, src) for c in s["COM"] for src in ("dom", "imp"))


def test_every_parent_shares_sum_to_one(cal) -> None:  # noqa: ANN001
    """Node and leaf shares under each (parent, owner) with a child sum to 1."""
    tot = cal.values["alpha_t"].sum(axis=0) + cal.values["alpha_cs"].sum(axis=0)
    live = tot > 0
    np.testing.assert_allclose(tot[live], 1.0, rtol=1e-12)


def test_elasticities(cal) -> None:  # noqa: ANN001
    s, sig = cal.sets, cal.values["sigma_t"]
    node, own = s["NODE"].index, s["LOCUSR"].index
    data = cal.data
    for i in s["IND"]:
        assert sig[node("out"), own(i)] == 0.0
        assert sig[node("va"), own(i)] == 0.5
    for u in s["LOCFIN"]:
        assert sig[node("out"), own(u)] == 1.0
    for k, c in enumerate(s["COM"]):
        assert (sig[node(c), :] == data.sigma[k]).all()


def test_base_flows_add_up(cal) -> None:  # noqa: ANN001
    """At prices 1: an industry's output is its inputs plus value added; demand
    for a source is its users plus exports; GDP from both sides."""
    b, s = cal.base, cal.sets
    node, own = s["NODE"].index, s["LOCUSR"].index
    ni = len(s["IND"])
    xt = b["XT"]
    coms = [node(c) for c in s["COM"]]
    np.testing.assert_allclose(
        xt[node("out"), :ni], xt[coms, :ni].sum(0) + xt[node("va"), :ni], rtol=1e-12
    )
    np.testing.assert_allclose(
        xt[node("va"), :ni], xt[node("Capital"), :ni] + xt[node("Labor"), :ni]
    )
    sales = b["X"].sum(1)
    dom = [s["CS"].index(leaf(c, "dom")) for c in s["COM"]]
    sales[dom] += b["XEXP"]
    np.testing.assert_allclose(b["XDEM"], sales, rtol=1e-12)
    # COSTS(i) = SALES(i,dom): float32 data, 1e-6 relative
    np.testing.assert_allclose(xt[node("out"), :ni], b["XDEM"][dom], rtol=1e-6)
    assert b["GDPEXP"] == pytest.approx(b["GDPINC"], rel=1e-6)
    assert own("Hou") == ni


def test_small_dataset_numbers() -> None:
    cal = calibrate(load_simple("horridge_simple"))
    assert cal.base["GDPINC"] == 454.0
    assert cal.values["xexp0"][0] == 70.0
    # rsd has no labor: no edge Labor -> va for rsd
    s = cal.sets
    a = cal.values["alpha_t"]
    assert (
        a[s["NODE"].index("Labor"), s["NODE"].index("va"), s["LOCUSR"].index("rsd")]
        == 0
    )

"""CESTree, a nested CES block whose tree is read from a share table (ADR-0013).

The equations are MANAGE-WB's ``e_xfac``, ``e_pxfac`` and ``e_pxfacInd``
(``data/manage/gams/inc/model.inc:1253, 1307, 1361``), on toy trees. The toy
calibration below is written from the identities, not from the block: a parent's
value is the sum of its children's values (``x_p·p_p = Σ x_c·p_c``) and the share
is what makes the child demand hold,
``alpha = x_c/x_p·(λ_c·λ_top)^(1-σ)·(p_c/p_p)^σ``; an additive (volume
preserving) parent keeps ``x_p = Σ x_c`` instead, with the exhaustion price
``P``: ``alpha = x_c/x_p·λ_c^σ·(p_c/P)^σ``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.production import CESTree
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.residuals import block_residuals

OWNERS = ("o1", "o2")
FAMILIES = ("e_xfac", "e_pxfac", "e_pxfacInd")


def _tree_block(
    nodes: tuple[str, ...],
    parents: tuple[str, ...],
    alpha: dict[tuple[str, str, str], float],
    sigma: dict[tuple[str, str], float],
    *,
    additive: tuple[str, ...] = (),
    top: tuple[str, ...] = (),
    start: dict[str, Any] | None = None,
) -> CESTree:
    nn, npar, no = len(nodes), len(parents), len(OWNERS)
    a = np.zeros((nn, npar, no))
    for (c, p, o), v in alpha.items():
        a[nodes.index(c), parents.index(p), OWNERS.index(o)] = v
    s = np.zeros((npar, no))
    for (p, o), v in sigma.items():
        s[parents.index(p), OWNERS.index(o)] = v
    values = {
        "alpha": a,
        "sigma": s,
        "additive": np.array([p in additive for p in parents], dtype=float),
        "top": np.array([p in top for p in parents], dtype=float),
    }
    return CESTree(
        values=values,
        start=start or {},
        quantity="xfac",
        price="pxfac",
        index_price="pxfacInd",
        shifter="lambdaxfac",
        node_set="N",
        parent_set="P",
        owner_set="O",
        alpha="alpha",
        sigma="sigma",
        additive="additive",
        top="top",
    )


def _build(block: CESTree, nodes: tuple[str, ...], parents: tuple[str, ...]) -> Any:
    model = Model(name="toy_tree")
    model.add_sets(
        [
            ESet(name="N", elements=nodes),
            ESet(name="P", elements=parents),
            ESet(name="O", elements=OWNERS),
        ]
    )
    model.add_block(block)
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def _put(pm: Any, name: str, cells: dict[Any, float]) -> None:
    var = getattr(pm, name)
    for key, v in cells.items():
        var[key].value = v


def _families(pm: Any) -> list[str]:
    return [f for f in FAMILIES if pm.find_component(f"{f}_con") is not None]


def _worst(pm: Any) -> float:
    res = block_residuals(pm, _families(pm))
    return max(abs(r) for rows in res.values() for r in rows.values())


# --- a two-level tree: y (top) -> va, nd; va -> k, l -----------------------

NODES = ("y", "va", "nd", "k", "l")
PARENTS = ("y", "va")
CHILDREN = {"y": ("va", "nd"), "va": ("k", "l")}


def _calibrated_two_level(
    sigma: float, moving: tuple[str, ...] = ()
) -> tuple[Any, dict[str, dict]]:
    """The two-level tree at a point where every row holds, by construction."""
    x = {("k", "o1"): 3.0, ("l", "o1"): 5.0, ("nd", "o1"): 7.0}
    x |= {("k", "o2"): 1.5, ("l", "o2"): 0.4, ("nd", "o2"): 2.5}
    p = {("k", "o1"): 1.3, ("l", "o1"): 0.8, ("nd", "o1"): 1.1}
    p |= {("k", "o2"): 0.7, ("l", "o2"): 1.6, ("nd", "o2"): 0.9}
    p |= {("va", "o1"): 1.2, ("y", "o1"): 0.95, ("va", "o2"): 0.85, ("y", "o2"): 1.4}
    lam = {(n, o): 1.0 + 0.03 * i + 0.05 * j for i, n in enumerate(NODES)
           for j, o in enumerate(OWNERS)}  # fmt: skip
    alpha: dict[tuple[str, str, str], float] = {}
    for o in OWNERS:
        for par in ("va", "y"):  # bottom up
            kids = CHILDREN[par]
            x[(par, o)] = sum(x[(c, o)] * p[(c, o)] for c in kids) / p[(par, o)]
            for c in kids:
                lam_c = lam[(c, o)] * (lam[(par, o)] if par == "y" else 1.0)
                alpha[(c, par, o)] = (
                    x[(c, o)] / x[(par, o)] * lam_c ** (1 - sigma)
                    * (p[(c, o)] / p[(par, o)]) ** sigma
                )  # fmt: skip
    sig = {(par, o): sigma for par in PARENTS for o in OWNERS}
    block = _tree_block(NODES, PARENTS, alpha, sig, top=("y",))
    if moving:
        block = _moving(block, moving, PARENTS)
    pm = _build(block, NODES, PARENTS)
    point = {"xfac": x, "pxfac": p, "lambdaxfac": lam}
    for name, cells in point.items():
        _put(pm, name, cells)
    return pm, point


def test_ces_tree_two_level_cd_limit() -> None:
    pm, point = _calibrated_two_level(sigma=1.01)
    res = block_residuals(pm, ["e_xfac", "e_pxfac"])
    # one demand row per (child, owner), one price row per (parent, owner)
    assert set(res["e_xfac"]) == {
        (c, o) for c in ("va", "nd", "k", "l") for o in OWNERS
    }
    assert set(res["e_pxfac"]) == {(p, o) for p in PARENTS for o in OWNERS}
    assert pm.find_component("e_pxfacInd_con") is None  # no additive parent
    assert _worst(pm) < 1e-12

    # doubling a parent's quantity doubles its children's demands
    x = point["xfac"]
    pm.xfac["va", "o1"].value = 2 * x[("va", "o1")]
    res = block_residuals(pm, ["e_xfac"])["e_xfac"]
    for c in ("k", "l"):
        assert res[(c, "o1")] == pytest.approx(-x[(c, "o1")], rel=1e-12)
    for c in ("k", "l"):
        pm.xfac[c, "o1"].value = 2 * x[(c, "o1")]
    res = block_residuals(pm, ["e_xfac"])["e_xfac"]
    assert max(abs(res[(c, "o1")]) for c in ("k", "l")) < 1e-12


def test_ces_tree_leontief_parent() -> None:
    """sigma = 0: xfac = alpha·xfac(parent)/lambda and pxfac = Σ alpha·pxfac/lambda
    (the Leontief branch, ``model.inc:1290, 1342-1355``)."""
    nodes, parents = ("v", "k", "l"), ("v",)
    alpha = {("k", "v", o): 0.3 for o in OWNERS} | {("l", "v", o): 0.6 for o in OWNERS}
    block = _tree_block(nodes, parents, alpha, {("v", o): 0.0 for o in OWNERS})
    pm = _build(block, nodes, parents)
    x = {("v", "o1"): 4.0, ("k", "o1"): 1.1, ("l", "o1"): 2.9}
    p = {("v", "o1"): 1.7, ("k", "o1"): 1.2, ("l", "o1"): 0.6}
    lam = {("v", "o1"): 1.4, ("k", "o1"): 1.25, ("l", "o1"): 0.8}
    for name, cells in (("xfac", x), ("pxfac", p), ("lambdaxfac", lam)):
        _put(pm, name, cells)
    res = block_residuals(pm, ["e_xfac", "e_pxfac"])
    for c in ("k", "l"):
        want = x[(c, "o1")] - alpha[(c, "v", "o1")] * x[("v", "o1")] / lam[(c, "o1")]
        assert res["e_xfac"][(c, "o1")] == pytest.approx(want, rel=1e-12)
    unit_cost = sum(
        alpha[(c, "v", "o1")] * p[(c, "o1")] / lam[(c, "o1")] for c in ("k", "l")
    )
    assert res["e_pxfac"][("v", "o1")] == pytest.approx(
        p[("v", "o1")] - unit_cost, rel=1e-12
    )


def test_ces_tree_multiple_parents() -> None:
    """A child under two parents has one row: the sum of both demands
    (``model.inc:1256``, ``sum(fpPar $ p_alphaXfac, ...)``)."""
    nodes, parents = ("p1", "p2", "n", "m"), ("p1", "p2")
    alpha = {("n", "p1", "o1"): 0.4, ("m", "p1", "o1"): 0.5, ("n", "p2", "o1"): 0.7}
    sigma = {("p1", "o1"): 0.5, ("p2", "o1"): 2.0}
    pm = _build(_tree_block(nodes, parents, alpha, sigma), nodes, parents)
    x = {("p1", "o1"): 3.0, ("p2", "o1"): 2.0, ("n", "o1"): 1.0, ("m", "o1"): 1.0}
    p = {("p1", "o1"): 1.1, ("p2", "o1"): 0.9, ("n", "o1"): 1.3, ("m", "o1"): 1.0}
    lam = dict.fromkeys(x, 1.0) | {("n", "o1"): 1.2}
    for name, cells in (("xfac", x), ("pxfac", p), ("lambdaxfac", lam)):
        _put(pm, name, cells)
    rows = block_residuals(pm, ["e_xfac"])["e_xfac"]
    assert set(rows) == {("n", "o1"), ("m", "o1")}  # one row for n, none in o2

    def demand(par: str) -> float:
        s = sigma[(par, "o1")]
        return (
            alpha[("n", par, "o1")] * x[(par, "o1")] * 1.2 ** (s - 1)
            * (p[(par, "o1")] / p[("n", "o1")]) ** s
        )  # fmt: skip

    assert rows[("n", "o1")] == pytest.approx(
        1.0 - demand("p1") - demand("p2"), rel=1e-12
    )


def test_ces_tree_additive() -> None:
    """An additive (volume preserving) parent has an exhaustion-price row
    ``e_pxfacInd``, its price rows use ``pxfacInd``, and the shifter enters as
    ``lambda^(-sigma)`` (``model.inc:1280-1282, 1307-1375``)."""
    nodes, parents = ("e", "c1", "c2", "v", "k"), ("e", "v")
    sigma, big_p = 0.7, 1.1  # not 0.5, where -σ = σ - 1
    x = {("c1", "o1"): 2.0, ("c2", "o1"): 3.0}
    p = {("c1", "o1"): 1.4, ("c2", "o1"): 0.7}
    lam = {("c1", "o1"): 1.3, ("c2", "o1"): 0.9, ("e", "o1"): 1.0}
    x[("e", "o1")] = x[("c1", "o1")] + x[("c2", "o1")]
    p[("e", "o1")] = (
        sum(x[(c, "o1")] * p[(c, "o1")] for c in ("c1", "c2")) / x[("e", "o1")]
    )
    alpha = {
        (c, "e", "o1"): x[(c, "o1")] / x[("e", "o1")] * lam[(c, "o1")] ** sigma
        * (p[(c, "o1")] / big_p) ** sigma
        for c in ("c1", "c2")
    }  # fmt: skip
    alpha[("k", "v", "o1")] = 1.0  # a standard parent beside it
    block = _tree_block(
        nodes, parents, alpha, {("e", "o1"): sigma, ("v", "o1"): 0.5}, additive=("e",)
    )
    pm = _build(block, nodes, parents)
    for name, cells in (("xfac", x), ("pxfac", p), ("lambdaxfac", lam)):
        _put(pm, name, cells)
    pm.pxfacInd["e", "o1"].value = big_p
    res = block_residuals(pm, ["e_xfac", "e_pxfac", "e_pxfacInd"])
    assert set(res["e_pxfacInd"]) == {("e", "o1")}  # the additive parent only
    for fam in ("e_pxfac", "e_pxfacInd"):
        assert abs(res[fam][("e", "o1")]) < 1e-12, fam
    for c in ("c1", "c2"):
        assert abs(res["e_xfac"][(c, "o1")]) < 1e-12
    # the exponent of lambda is -sigma: move lambda and the row moves by it
    pm.lambdaxfac["c1", "o1"].value = 2.0
    got = block_residuals(pm, ["e_xfac"])["e_xfac"][("c1", "o1")]
    want = (
        x[("c1", "o1")]
        - alpha[("c1", "e", "o1")]
        * x[("e", "o1")]
        * 2.0 ** (-sigma)
        * (big_p / p[("c1", "o1")]) ** sigma
    )
    assert got == pytest.approx(want, rel=1e-12)


def test_ces_tree_leaf_fields_come_together() -> None:
    """Leaves of another family need their set, shares, quantity, price and
    coefficient: a partial set of the five fields is refused."""
    with pytest.raises(ValueError, match="leaf_set"):
        CESTree(
            quantity="q", price="p", node_set="N", owner_set="O", alpha="a",
            sigma="s", leaf_quantity="xa",
        )  # fmt: skip


# --- leaves of another family: MANAGE's demand tree ------------------------
# e_xak, e_pxak, e_xaoa (model.inc:2303-2352): the nests are xak(owner, nest),
# indexed owner first as GAMS indexes them; the leaves are goods xa(good,
# owner) priced at chi(good)·paf(good, owner); the shifter lambdaOa(owner,
# good, nest) is the leaf_shifter field, and a nest child has none. The leaf
# row is named after the leaf quantity and the owner set: e_xa + oa = e_xaoa.

GOODS = ("g1", "g2", "g3")


class _Leaves(Block):
    """Declares the leaf family (xa, paf) over (I, O), as another block would."""

    name: str = "Leaves"

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        for name in ("xa", "paf"):
            variables[name] = Variable(
                name=name, value=np.ones((len(GOODS), len(OWNERS))),
                domains=("I", "oa"), domain="Reals",
            )  # fmt: skip
        return []


def _demand_tree(
    nests: tuple[str, ...],
    nest_alpha: dict[tuple[str, str, str], float],
    leaf_alpha: dict[tuple[str, str, str], float],
    sigma: dict[tuple[str, str], float],
    chi: dict[str, float],
) -> Any:
    """Built model of a demand tree; shares keyed (owner, child, parent)."""
    no, nk, ng = len(OWNERS), len(nests), len(GOODS)
    afk, af = np.zeros((no, nk, nk)), np.zeros((no, ng, nk))
    for (o, c, p), v in nest_alpha.items():
        afk[OWNERS.index(o), nests.index(c), nests.index(p)] = v
    for (o, g, p), v in leaf_alpha.items():
        af[OWNERS.index(o), GOODS.index(g), nests.index(p)] = v
    sig = np.zeros((no, nk))
    for (o, p), v in sigma.items():
        sig[OWNERS.index(o), nests.index(p)] = v
    block = CESTree(
        name="DemandTree",
        values={"afk": afk, "af": af, "sigmaC": sig,
                "chi": np.array([chi[g] for g in GOODS])},
        quantity="xak", price="pxak", leaf_shifter="lambdaOa",
        node_set="K", owner_set="oa", owner_first=True,
        alpha="afk", sigma="sigmaC",
        leaf_set="I", leaf_alpha="af", leaf_quantity="xa", leaf_price="paf",
        leaf_coef="chi",
    )  # fmt: skip
    model = Model(name="toy_demand_tree")
    model.add_sets(
        [
            ESet(name="K", elements=nests),
            ESet(name="I", elements=GOODS),
            ESet(name="oa", elements=OWNERS),
        ]
    )
    model.add_block(_Leaves())
    model.add_block(block)
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


DEMAND = ("e_xak", "e_pxak", "e_xaoa")


def test_demand_tree_calibrated_point_holds() -> None:
    """top -> {sub (a nest), g3}; sub -> {g1, g2}. The shares are written from
    the identities (value of a parent = Σ value of its children, leaf price
    chi·paf, the edge shifter): every row of the three families holds, and the
    families carry GAMS's indices (owner first for the nests, good first for
    the leaves)."""
    nests = ("top", "sub")
    sigma = {("o1", "top"): 0.6, ("o1", "sub"): 1.5}
    sigma |= {("o2", "top"): 0.25, ("o2", "sub"): 2.0}
    chi = {"g1": 1.2, "g2": 0.9, "g3": 1.05}
    xa = {(g, o): 1.0 + 0.7 * k + 0.3 * j for k, g in enumerate(GOODS)
          for j, o in enumerate(OWNERS)}  # fmt: skip
    paf = {(g, o): 0.8 + 0.15 * k + 0.2 * j for k, g in enumerate(GOODS)
           for j, o in enumerate(OWNERS)}  # fmt: skip
    edges = {("g1", "sub"): 1.1, ("g2", "sub"): 0.95, ("g3", "top"): 1.2}
    lam = {(o, g, p): v + 0.1 * j for j, o in enumerate(OWNERS)
           for (g, p), v in edges.items()}  # fmt: skip
    pxak = {("o1", "sub"): 1.3, ("o1", "top"): 0.9}
    pxak |= {("o2", "sub"): 0.7, ("o2", "top"): 1.15}
    xak: dict[tuple[str, str], float] = {}
    nest_alpha: dict[tuple[str, str, str], float] = {}
    leaf_alpha: dict[tuple[str, str, str], float] = {}
    for o in OWNERS:
        p_leaf = {g: chi[g] * paf[(g, o)] for g in GOODS}
        value_sub = sum(xa[(g, o)] * p_leaf[g] for g in ("g1", "g2"))
        xak[(o, "sub")] = value_sub / pxak[(o, "sub")]
        value_top = value_sub + xa[("g3", o)] * p_leaf["g3"]
        xak[(o, "top")] = value_top / pxak[(o, "top")]
        for g, par in (("g1", "sub"), ("g2", "sub"), ("g3", "top")):
            s = sigma[(o, par)]
            leaf_alpha[(o, g, par)] = (
                xa[(g, o)] / xak[(o, par)] * lam[(o, g, par)] ** (1 - s)
                * (p_leaf[g] / pxak[(o, par)]) ** s
            )  # fmt: skip
        s = sigma[(o, "top")]
        nest_alpha[(o, "sub", "top")] = (
            xak[(o, "sub")] / xak[(o, "top")]
            * (pxak[(o, "sub")] / pxak[(o, "top")]) ** s
        )  # fmt: skip
    pm = _demand_tree(nests, nest_alpha, leaf_alpha, sigma, chi)
    for name, cells in (("xa", xa), ("paf", paf), ("lambdaOa", lam),
                        ("pxak", pxak), ("xak", xak)):  # fmt: skip
        _put(pm, name, cells)
    res = block_residuals(pm, DEMAND)
    assert set(res["e_xak"]) == {(o, "sub") for o in OWNERS}
    assert set(res["e_pxak"]) == {(o, n) for o in OWNERS for n in nests}
    assert set(res["e_xaoa"]) == {(g, o) for g in GOODS for o in OWNERS}
    worst = max(abs(r) for rows in res.values() for r in rows.values())
    assert worst < 1e-12


def test_demand_tree_rows_at_any_point() -> None:
    """At an arbitrary point each row is GAMS's form: a good in two nests sums
    both demands, each with its own edge shifter (e_xaoa, model.inc:2335); a
    nest child has no shifter (e_xak, :2303); the dual price mixes goods at
    chi·paf/lambda and child nests at pxak (e_pxak, :2315); sigma = 0 is the
    Leontief branch."""
    nests = ("top", "sub")
    sigma = {("o1", "top"): 0.6, ("o1", "sub"): 0.0}
    chi = {"g1": 1.2, "g2": 0.9, "g3": 1.05}
    nest_alpha = {("o1", "sub", "top"): 0.55}
    leaf_alpha = {("o1", "g1", "sub"): 0.3, ("o1", "g2", "sub"): 0.6,
                  ("o1", "g2", "top"): 0.25, ("o1", "g3", "top"): 0.4}  # fmt: skip
    pm = _demand_tree(nests, nest_alpha, leaf_alpha, sigma, chi)
    xa = {("g1", "o1"): 1.7, ("g2", "o1"): 2.3, ("g3", "o1"): 0.6}
    paf = {("g1", "o1"): 1.1, ("g2", "o1"): 0.85, ("g3", "o1"): 1.3}
    lam = {("o1", "g1", "sub"): 1.15, ("o1", "g2", "sub"): 0.9,
           ("o1", "g2", "top"): 1.25, ("o1", "g3", "top"): 0.8}  # fmt: skip
    xak = {("o1", "top"): 5.0, ("o1", "sub"): 2.2}
    pxak = {("o1", "top"): 1.4, ("o1", "sub"): 0.75}
    for name, cells in (("xa", xa), ("paf", paf), ("lambdaOa", lam),
                        ("pxak", pxak), ("xak", xak)):  # fmt: skip
        _put(pm, name, cells)
    res = block_residuals(pm, DEMAND)
    assert set(res["e_xak"]) == {("o1", "sub")}
    assert set(res["e_xaoa"]) == {(g, "o1") for g in GOODS}
    s = sigma[("o1", "top")]

    def leaf_price(g: str) -> float:
        return chi[g] * paf[(g, "o1")]

    def ces(g: str, par: str) -> float:  # model.inc:2337-2345
        return (
            leaf_alpha[("o1", g, par)] * xak[("o1", par)]
            * lam[("o1", g, par)] ** (s - 1)
            * (pxak[("o1", par)] / leaf_price(g)) ** s
        )  # fmt: skip

    def leontief(g: str) -> float:  # model.inc:2350-2352
        return leaf_alpha[("o1", g, "sub")] * xak[("o1", "sub")] / lam[("o1", g, "sub")]

    want = {
        "g1": xa[("g1", "o1")] - leontief("g1"),
        "g2": xa[("g2", "o1")] - leontief("g2") - ces("g2", "top"),
        "g3": xa[("g3", "o1")] - ces("g3", "top"),
    }
    for g, w in want.items():
        assert res["e_xaoa"][(g, "o1")] == pytest.approx(w, rel=1e-12), g
    nest = (
        xak[("o1", "sub")]
        - nest_alpha[("o1", "sub", "top")]
        * xak[("o1", "top")]
        * (pxak[("o1", "top")] / pxak[("o1", "sub")]) ** s
    )
    assert res["e_xak"][("o1", "sub")] == pytest.approx(nest, rel=1e-12)
    top = (
        sum(
            leaf_alpha[("o1", g, "top")]
            * (leaf_price(g) / lam[("o1", g, "top")]) ** (1 - s)
            for g in ("g2", "g3")
        )
        + nest_alpha[("o1", "sub", "top")] * pxak[("o1", "sub")] ** (1 - s)
    ) ** (1 / (1 - s))
    assert res["e_pxak"][("o1", "top")] == pytest.approx(
        pxak[("o1", "top")] - top, rel=1e-12
    )
    sub = sum(
        leaf_alpha[("o1", g, "sub")] * leaf_price(g) / lam[("o1", g, "sub")]
        for g in ("g1", "g2")
    )
    assert res["e_pxak"][("o1", "sub")] == pytest.approx(
        pxak[("o1", "sub")] - sub, rel=1e-12
    )


def _leaf_tree_model(**kw: Any) -> Any:
    """A built model of a one-nest tree with leaves, extra CESTree fields ``kw``."""
    no, ng = len(OWNERS), len(GOODS)
    afk = np.zeros((no, 2, 2))
    afk[:, 1, 0] = 1.0  # k2 is a child of k1
    block = CESTree(
        name="DemandTree",
        values={"afk": afk, "af": np.ones((no, ng, 2)),
                "sigmaC": np.full((no, 2), 2.0), "chi": np.ones(ng)},
        quantity="xak", price="pxak", node_set="K", owner_set="oa",
        owner_first=True, alpha="afk", sigma="sigmaC",
        leaf_set="I", leaf_alpha="af", leaf_quantity="xa", leaf_price="paf",
        leaf_coef="chi", **kw,
    )  # fmt: skip
    model = Model(name="toy_leaf_row")
    model.add_sets(
        [
            ESet(name="K", elements=("k1", "k2")),
            ESet(name="I", elements=GOODS),
            ESet(name="oa", elements=OWNERS),
        ]
    )
    model.add_block(_Leaves())
    model.add_block(block)
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def test_ces_tree_leaf_row_name_is_a_field() -> None:
    """The leaf row is e_<leaf_quantity><owner_set> unless ``leaf_row`` names it."""
    default = _leaf_tree_model()
    assert default.find_component("e_xaoa_con") is not None
    renamed = _leaf_tree_model(leaf_row="e_goods")
    assert renamed.find_component("e_goods_con") is not None
    assert renamed.find_component("e_xaoa_con") is None


def test_ces_tree_refuses_a_name_that_is_leaf_and_node() -> None:
    """A good that is also a nest would read the wrong share: refused."""
    no, ng = len(OWNERS), len(GOODS)
    block = CESTree(
        name="DemandTree",
        values={"afk": np.zeros((no, ng, ng)), "af": np.ones((no, ng, ng)),
                "sigmaC": np.ones((no, ng)), "chi": np.ones(ng)},
        quantity="xak", price="pxak", node_set="I", owner_set="oa",
        owner_first=True, alpha="afk", sigma="sigmaC",
        leaf_set="I", leaf_alpha="af", leaf_quantity="xa", leaf_price="paf",
        leaf_coef="chi",
    )  # fmt: skip
    model = Model(name="toy_clash")
    model.add_sets([ESet(name="I", elements=GOODS), ESet(name="oa", elements=OWNERS)])
    model.add_block(_Leaves())
    with pytest.raises(ValueError, match="both"):
        model.add_block(block)
        PyomoBackend().build(model)


def test_ces_tree_refuses_a_top_shifter_with_leaves() -> None:
    """lam(top) would reach node children but not leaf edges: refused."""
    no, ng = len(OWNERS), len(GOODS)
    block = CESTree(
        name="DemandTree",
        values={"afk": np.ones((no, 2, 2)), "af": np.ones((no, ng, 2)),
                "sigmaC": np.full((no, 2), 2.0), "chi": np.ones(ng),
                "top": np.array([1.0, 0.0])},
        quantity="xak", price="pxak", shifter="lam", top="top",
        node_set="K", owner_set="oa", owner_first=True,
        alpha="afk", sigma="sigmaC",
        leaf_set="I", leaf_alpha="af", leaf_quantity="xa", leaf_price="paf",
        leaf_coef="chi",
    )  # fmt: skip
    model = Model(name="toy_top_leaves")
    model.add_sets(
        [
            ESet(name="K", elements=("k1", "k2")),
            ESet(name="I", elements=GOODS),
            ESet(name="oa", elements=OWNERS),
        ]
    )
    model.add_block(_Leaves())
    with pytest.raises(NotImplementedError, match="top shifter"):
        model.add_block(block)
        PyomoBackend().build(model)


def _cd_point(sigma: float) -> tuple[Any, dict[str, dict]]:
    """One parent ``v`` over ``k``, ``l``, value shares summing to 1, every row
    holding by construction: ``P = prod (p/lam)^alpha`` at sigma = 1."""
    nodes, parents = ("v", "k", "l"), ("v",)
    share = {"k": 0.35, "l": 0.65}
    alpha = {(c, "v", o): share[c] for c in ("k", "l") for o in OWNERS}
    block = _tree_block(nodes, parents, alpha, {("v", o): sigma for o in OWNERS})
    pm = _build(block, nodes, parents)
    p = {("k", "o1"): 1.3, ("l", "o1"): 0.7, ("k", "o2"): 0.9, ("l", "o2"): 1.4}
    lam = {(n, o): 1.0 + 0.1 * i + 0.05 * j for i, n in enumerate(nodes)
           for j, o in enumerate(OWNERS)}  # fmt: skip
    x: dict[tuple[str, str], float] = {}
    for o in OWNERS:
        p[("v", o)] = float(
            np.prod([(p[(c, o)] / lam[(c, o)]) ** share[c] for c in ("k", "l")])
        )
        x[("v", o)] = 5.0
        for c in ("k", "l"):
            x[(c, o)] = share[c] * x[("v", o)] * p[("v", o)] / p[(c, o)]
    point = {"xfac": x, "pxfac": p, "lambdaxfac": lam}
    for name, cells in point.items():
        _put(pm, name, cells)
    return pm, point


def test_ces_tree_cobb_douglas_parent() -> None:
    """sigma = 1: the dual price is ``P·λ_top = prod (p/λ)^alpha`` (the CES dual's
    limit when the shares sum to 1) and the demand ``x = alpha·q·P/p``."""
    pm, _ = _cd_point(1.0)
    assert _worst(pm) < 1e-12


def test_ces_tree_cobb_douglas_is_the_ces_limit() -> None:
    """The sigma = 1 rows are the limit of the CES rows: at sigma = 1 +- 1e-6
    the CD point leaves residuals of order 1e-6."""
    for s in (1 - 1e-6, 1 + 1e-6):
        pm, _ = _cd_point(1.0)
        near, _ = _cd_point(s)
        for name in ("xfac", "pxfac", "lambdaxfac"):
            for key in getattr(pm, name):
                getattr(near, name)[key].value = getattr(pm, name)[key].value
        assert 0 < _worst(near) < 1e-5


def test_ces_tree_cobb_douglas_needs_shares_summing_to_one() -> None:
    nodes, parents = ("v", "k", "l"), ("v",)
    alpha = {(c, "v", o): 0.4 for c in ("k", "l") for o in OWNERS}
    block = _tree_block(nodes, parents, alpha, {("v", o): 1.0 for o in OWNERS})
    with pytest.raises(ValueError, match="sum to 1"):
        _build(block, nodes, parents)


# --- shares that move: share_shifter ---------------------------------------


def _moving(block: CESTree, flagged: tuple[str, ...], parents: tuple[str, ...]) -> Any:
    flags = np.array([[float(p in flagged)] * len(OWNERS) for p in parents])
    return block.model_copy(
        update={
            "values": {**block.values, "moving": flags},
            "share_shifter": "shift",
            "shifted_parents": "moving",
        }
    )


def test_the_shifter_multiplies_the_shares_of_the_flagged_parents_only() -> None:
    """The quantity of ``k`` with its share 10 % higher and every price in place is
    10 % higher; ``nd``, whose parent is not flagged, keeps its own."""
    pm, levels = _calibrated_two_level(0.6, moving=("va",))
    assert _worst(pm) < 1e-12  # the shifter starts at 1
    for n in ("k", "nd"):
        pm.shift[n, "o1"].value = 1.1
    rows = block_residuals(pm, ["e_xfac"])["e_xfac"]
    x = levels["xfac"]
    assert rows[("k", "o1")] == pytest.approx(-0.1 * x[("k", "o1")], rel=1e-9)
    assert rows[("nd", "o1")] == pytest.approx(0.0, abs=1e-12)


def test_shares_that_move_need_one_parent_and_an_elasticity_not_one() -> None:
    nodes, parents = ("t", "p", "q", "c", "d"), ("t", "p", "q")
    alpha = {("p", "t", o): 0.5 for o in OWNERS} | {("q", "t", o): 0.5 for o in OWNERS}
    alpha |= {(c, q, o): 0.5 for c in "cd" for q in "pq" for o in OWNERS}
    sigma = {(q, o): 0.5 for q in parents for o in OWNERS}
    block = _tree_block(nodes, parents, alpha, sigma, top=("t",))
    with pytest.raises(ValueError, match="two parents whose shares move"):
        _build(_moving(block, ("p", "q"), parents), nodes, parents)
    cobb = _tree_block(nodes, parents, alpha, dict.fromkeys(sigma, 1.0), top=("t",))
    with pytest.raises(NotImplementedError, match="sigma other than 1"):
        _build(_moving(cobb, ("p",), parents), nodes, parents)
    with pytest.raises(NotImplementedError, match="needs shifted_parents"):
        _build(block.model_copy(update={"share_shifter": "shift"}), nodes, parents)

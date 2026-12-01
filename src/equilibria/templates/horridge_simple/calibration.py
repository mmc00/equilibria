"""SIMPLE's calibration: every base price 1, so every base quantity is its HAR
value and every parameter a value share (design, "Calibration").

The tree (``CESTree``, ADR-0013) has one owner per local user (LOCUSR) and the
nodes ``out`` (an owner's top), ``va`` (value added), the two factors and one
composite per commodity; its leaves are the sources ``<c>.dom`` and ``<c>.imp``
(set CS). Industries: ``out`` is Leontief (sigma 0) over the composites and
``va``; ``va`` is CES (``sigma_va``, 0.5 in the TABLO) over the factors.
Final users: ``out`` is Cobb-Douglas (sigma 1) over the composites. Every
composite is CES (``SIGMA(c)``) over its two sources. A zero value is no edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from equilibria.templates.horridge_simple.data import SOURCES, SimpleData

TOP, VA = "out", "va"
SIGMA_VA = 0.5  # E_xfac
ETA_EXP = 5.0  # E_xexp


def leaf(com: str, src: str) -> str:
    """The CS element of a source of a commodity."""
    return f"{com}.{src}"


@dataclass
class Calibration:
    data: SimpleData
    sets: dict[str, tuple[str, ...]]
    values: dict[str, Any]
    base: dict[str, Any] = field(default_factory=dict)


def calibrate(
    data: SimpleData, sigma_va: float = SIGMA_VA, eta_exp: float = ETA_EXP
) -> Calibration:
    coms, inds, facs = data.coms, data.inds, data.facs
    locfin, locusr = data.locfin, data.locusr
    nodes = (TOP, VA, *facs, *coms)
    if len(set(nodes)) != len(nodes):
        raise ValueError(f"commodity names clash with {TOP}, {VA} or a factor")
    cs = tuple(leaf(c, s) for c in coms for s in SOURCES)
    nc, ni, nu = len(coms), len(inds), len(locusr)
    nn, ncs = len(nodes), len(cs)
    n = {name: k for k, name in enumerate(nodes)}
    use = data.use[:, :, :nu]  # (c, s, u), local users
    use_s = use.sum(axis=1)  # (c, u)
    valadd = data.factor.sum(axis=0)
    costs = data.costs()
    exports = data.use[:, 0, nu]
    vgdp = float(valadd.sum())

    def share(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    alpha_t = np.zeros((nn, nn, nu))  # (child, parent, owner)
    sigma_t = np.zeros((nn, nu))  # (parent, owner)
    alpha_cs = np.zeros((ncs, nn, nu))  # (leaf, parent, owner)
    for k, c in enumerate(coms):
        alpha_t[n[c], n[TOP], :] = share(use_s[k], costs)
        sigma_t[n[c], :] = data.sigma[k]
        for j, s in enumerate(SOURCES):
            alpha_cs[cs.index(leaf(c, s)), n[c], :] = share(use[k, j], use_s[k])
    alpha_t[n[VA], n[TOP], :ni] = valadd / costs[:ni]
    for f, fac in enumerate(facs):
        alpha_t[n[fac], n[VA], :ni] = share(data.factor[f], valadd)
    sigma_t[n[TOP], :ni] = 0.0
    sigma_t[n[TOP], ni:] = 1.0
    sigma_t[n[VA], :ni] = sigma_va

    xt = np.zeros((nn, nu))
    xt[n[TOP], :] = costs
    xt[n[VA], :ni] = valadd
    for f, fac in enumerate(facs):
        xt[n[fac], :ni] = data.factor[f]
    for k, c in enumerate(coms):
        xt[n[c], :] = use_s[k]
    x = use.reshape(ncs, nu)  # CS order is (c, s), the HAR's
    sales = data.use.sum(axis=2).reshape(ncs).copy()
    exp_v, imp_v = float(exports.sum()), float(data.use[:, 1, :].sum())
    values = {
        "alpha_t": alpha_t,
        "sigma_t": sigma_t,
        "alpha_cs": alpha_cs,
        "one_cs": np.ones(ncs),
        "pa_cells": (x > 0).astype(float),
        "xexp0": exports.copy(),
        "eta_exp": np.asarray(eta_exp),
    }
    base = {
        "XT": xt,
        "PT": np.ones((nn, nu)),
        "LAM": np.ones((nn, nu)),
        "X": x.copy(),
        "PA": np.ones((ncs, nu)),
        "RATE": np.zeros((ncs, nu)),
        "P": np.ones(ncs),
        "XDEM": sales,
        "XEXP": exports.copy(),
        "FQEXP": np.ones(nc),
        "PHI": np.asarray(1.0),
        "PFIMP": np.ones(nc),
        "WTOT": costs[ni:].copy(),
        "FTOT": costs[ni:] / vgdp,
        "GDPINC": vgdp,
        "XGDP": vgdp,
        "GDPEXP": float(costs[ni:].sum()) + exp_v - imp_v,
        "BTOGDP": (exp_v - imp_v) / vgdp,
        "XFAC_I": data.factor.sum(axis=1),
        "FFAC_I": np.ones(len(facs)),
        "FFAC": np.ones((len(facs), ni)),
        "AFAC": np.ones((len(facs), ni)),
    }
    sets = {
        "COM": coms,
        "IND": inds,
        "FAC": facs,
        "LOCFIN": locfin,
        "LOCUSR": locusr,
        "NODE": nodes,
        "CS": cs,
    }
    return Calibration(data=data, sets=sets, values=values, base=base)

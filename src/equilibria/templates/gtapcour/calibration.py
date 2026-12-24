"""GTAPCOUR's calibration: gtap6's, plus the Cournot base point.

gtap6's ``calibrate`` gives every base market price 1 and the output-tax power
``TO0 = PS0 = VOA/VOM``. GTAPCOUR changes one thing there: on an oligopoly
cell the supply price is ``PS AC_MARKUP = TO PM`` (SUPPLYPRICES), so
``TO0 = AC_MARKUP0 VOA/VOM``. Morocco's oligopolies are not at zero profits,
and its apparent output tax in the data (``VOM/VOA``) is the markup: ``TO0``
comes out at 0.9987 to 1.0009 (design, "Template on gtap6's blocks"). EU and
ROW are calibrated at zero profits, so their ``TO0`` stays ``VOA/VOM``.

The Cournot base point (``ZETA``, ``DELAST``, the markups) is computed from
the base values, the scale ``SCAL`` and the conjectural variation ``CVR``:
``ZETA`` is the TABLO's E_ZETA at base prices 1, and ``DELAST = ESUBD + (1 -
ESUBD) ZETA``. The TABLO derives E_DELAST for ESUBD = ESUBM but neither checks
it nor reads ESUBM there; with ESUBD != ESUBM we read
ESUBD only, as GEMPACK does (maintainer, 2026-12-06).
"""

from __future__ import annotations

import numpy as np

from equilibria.blocks.competition import cournot_base
from equilibria.templates.gtap6.calibration import Calibration
from equilibria.templates.gtap6.calibration import calibrate as calibrate_gtap6
from equilibria.templates.gtapcour.data import GtapcourData

TAXES: tuple[str, ...] = ("TPC", "TGC", "TIU", "TFU", "TOUT", "TEX", "TIM", "TINC")


def perceived_zeta(cal: Calibration, olig: tuple[str, ...]) -> np.ndarray:
    """E_ZETA at base prices 1, over (OLIG, REG): a firm's sales share in
    each market times its share of that market, summed over markets
    (exports to each destination and domestic sales)."""
    trad, nr = cal.sets["TRAD"], len(cal.sets["REG"])
    vxmd, vims = cal.raw["vxmd"], cal.raw["vims"]  # (T, R, R)
    vdm = np.asarray(cal.base["QDS"], dtype=float)  # (T, R)
    vom = np.asarray(cal.raw["vom_p"], dtype=float)[: len(trad)]  # (T, R)
    vim = np.asarray(cal.base["QIMT"], dtype=float).reshape(len(trad), nr)
    out = np.zeros((len(olig), nr))
    for a, i in enumerate(trad.index(g) for g in olig):
        for r in range(nr):
            z = sum(
                vxmd[i, r, s]
                / vom[i, r]
                * vims[i, r, s]
                / (vims[i, :, s].sum() + vdm[i, s])
                for s in range(nr)
            )
            out[a, r] = z + vdm[i, r] / vom[i, r] * vdm[i, r] / (vim[i, r] + vdm[i, r])
    return out


def calibrate(data: GtapcourData) -> Calibration:
    cal = calibrate_gtap6(data.base)
    olig, reg, trad = data.olig, cal.sets["REG"], cal.sets["TRAD"]
    oi = [trad.index(g) for g in olig]
    prod = cal.sets["PROD"]
    if (data.esubt[[prod.index(g) for g in olig]] != 0).any():
        raise ValueError(
            "GTAPCOUR: O_SCALE's levels row needs ESUBT = 0 on oligopolies"
        )
    zeta = perceived_zeta(cal, olig)
    esubd = data.esubd[oi]
    delast = esubd[:, None] + (1.0 - esubd[:, None]) * zeta
    high = np.argwhere(data.cvr >= delast)
    if len(high):
        i, r = high[0]
        raise ValueError(
            f"GTAPCOUR: CVR[{olig[i]},{reg[r]}] is {data.cvr[i, r]:.4g}; it must be "
            f"below the perceived elasticity, {delast[i, r]:.4g}"
        )
    base = cournot_base(data.scal, data.cvr, delast)
    nsav = cal.sets["NSAV"]
    ni = [nsav.index(g) for g in olig]
    to0 = np.array(cal.base["TO"], dtype=float)
    pm, ps = np.asarray(cal.base["PM"]), np.asarray(cal.base["PS"])
    to0[ni] = base["ac_markup"] * ps[ni] / pm[ni]
    one = np.ones((len(olig), len(reg)))
    cal.sets["OLIG"] = olig
    cal.base.update(
        TO=to0, ZETA=zeta, DELAST=delast, FIRMS=one, QOF=one.copy(),
        SCALE=data.scal.copy(), CDR=base["cdr"], CV=data.cvr.copy(),
        AC_MARKUP=base["ac_markup"], MC_MARKUP=base["mc_markup"],
        ENTRYSLACK=one.copy(), MKUPSLACK=np.zeros_like(one), OSCALE=one.copy(),
        DEL_TTAXR=np.zeros(len(reg)),
    )  # fmt: skip
    ttax = sum(np.asarray(cal.base[n], dtype=float) for n in TAXES)
    qo = np.asarray(cal.base["QO"], dtype=float)
    cal.values.update(
        esubd_olig=esubd, cournot_s0=data.scal.copy(), cournot_cv0=data.cvr.copy(),
        cournot_acm0=base["ac_markup"], cournot_q0=qo[ni],
        ttaxr0=ttax / np.asarray(cal.base["Y"], dtype=float),
    )  # fmt: skip
    cal.raw["cournot"] = data
    return cal

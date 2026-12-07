"""Cournot, the shared oligopoly block (``equilibria.blocks.competition``).

Its rows are the levels forms of GTAPCOUR's Cournot module
(``data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab``, 3938-4195). The
toy here is not GTAP: two sectors in two regions, with names of its own. The
moved points are not built from the block's formulas: they come from
integrating the TABLO's linear equations (CDR_SCALE, OUTPUT_FIRM, O_SCALE with
VADEMAND at ESUBT = 0, UPD_CVRATIO, E_MC_MARKUP, CONSTANT_PROFITS) in many
small Euler steps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.competition import Cournot, cournot_base
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.residuals import block_residuals

SECTORS = ("steel", "cars")
REGIONS = ("north", "south")
FAMILIES = ("e_cdr", "e_scale", "e_qof", "e_cv", "e_acm", "e_mcm", "e_entry",
            "e_oscale")  # fmt: skip
S0 = np.array([[0.25, 0.04], [0.11, 0.30]])  # fixed cost over variable cost
CV0 = np.array([[0.2, 0.05], [0.4, 0.1]])  # conjectural variation
D0 = np.array([[4.0, 2.5], [3.0, 6.0]])  # perceived demand elasticity
X0 = np.array([[50.0, 8.0], [20.0, 3.0]])  # output


class _Given(Block):
    """Declares what Cournot reads, as other blocks would."""

    name: str = "Given"

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        for name in ("X", "EPS", "A"):
            variables[name] = Variable(
                name=name, value=np.ones((2, 2)), domains=("sec", "reg"),
                domain="Reals",
            )  # fmt: skip
        return []


def _model() -> Any:
    base = cournot_base(S0, CV0, D0)
    values = {"s0": S0, "cv0": CV0, "acm0": base["ac_markup"], "x0": X0}
    model = Model(name="toy_cournot")
    model.add_sets([ESet(name="sec", elements=SECTORS),
                    ESet(name="reg", elements=REGIONS)])  # fmt: skip
    model.add_block(_Given())
    model.add_block(
        Cournot(
            values=values,
            sector_set="sec",
            region_set="reg",
            output="X",
            elasticity="EPS",
            productivity="A",
            scale0="s0",
            cv0="cv0",
            markup0="acm0",
            output0="x0",
        )  # fmt: skip
    )
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def _cells() -> list[tuple[str, str]]:
    return [(s, r) for s in SECTORS for r in REGIONS]


def _put(pm: Any, point: dict[str, np.ndarray]) -> None:
    for name, arr in point.items():
        for i, s in enumerate(SECTORS):
            for j, r in enumerate(REGIONS):
                getattr(pm, name)[s, r].value = float(arr[i, j])


def _worst(pm: Any) -> float:
    res = block_residuals(pm, FAMILIES)
    for fam, rows in res.items():
        assert set(rows) == set(_cells()), fam
    return max(abs(r) for rows in res.values() for r in rows.values())


def test_base_markups_typed_by_hand() -> None:
    # S = 0.25, CV = 0.2, D = 4: AC = 1/(1.25 * 0.95), MC = 1.25 AC
    base = cournot_base(np.array([0.25]), np.array([0.2]), np.array([4.0]))
    assert base["ac_markup"][0] == pytest.approx(1 / 1.1875, rel=1e-15)
    assert base["mc_markup"][0] == pytest.approx(1.25 / 1.1875, rel=1e-15)
    assert base["cdr"][0] == pytest.approx(0.2, rel=1e-15)


def test_rows_hold_at_base() -> None:
    pm = _model()
    base = cournot_base(S0, CV0, D0)
    one = np.ones((2, 2))
    _put(pm, {"X": X0, "EPS": D0, "A": one, "FIRMS": one, "QOF": one,
              "SCALE": S0, "CDR": base["cdr"], "CV": CV0,
              "AC_MARKUP": base["ac_markup"], "MC_MARKUP": base["mc_markup"],
              "ENTRYSLACK": one, "MKUPSLACK": 0 * one, "OSCALE": one})  # fmt: skip
    assert _worst(pm) < 1e-14


def _tablo_path(qo: float, firms: float, n: int = 20000) -> dict[str, np.ndarray]:
    """The TABLO's linear Cournot equations integrated from the base to output
    ``qo`` times and firms ``firms`` times the base (equal-ratio path, ``n``
    Euler steps on the logs), at the base's DELAST, with mkupslack = 0 and
    oscale = 0. Returns the levels at the end."""
    lnS, lnA = np.log(S0), np.zeros_like(S0)
    lnCV, lnMC = np.log(CV0), np.log(cournot_base(S0, CV0, D0)["mc_markup"])
    ent = np.zeros_like(S0)  # cumulative entryslack, as a log
    dq, dn = np.log(qo) / n, np.log(firms) / n
    for _ in range(n):
        s = np.exp(lnS)
        dqof = dq - dn  # OUTPUT_FIRM: qof = qo - firms
        # O_SCALE (oscale = 0): ao = SCALE (qva - firms); VADEMAND, ESUBT = 0:
        # qva = qo - ao. So ao (1 + SCALE) = SCALE (qo - firms).
        da = s * dqof / (1 + s)
        dlnS = -dqof  # CDR_SCALE: p_SCALE = -qof
        dlnCV = -dn  # UPD_CVRATIO with mkupslack = 0: c_CV = -CV firms/100
        # E_MC_MARKUP and E_AC_MARKUP are levels equations: MC = (1+S) AC,
        # AC = 1/((1+S)(1 - CV/D)), so MC = 1/(1 - CV/D)
        cv_next = np.exp(lnCV + dlnCV)
        dlnMC = -np.log(1 - cv_next / D0) - lnMC
        # CONSTANT_PROFITS: p_MC = -[FC/(1-PR)] qof + entryslack, and
        # FC/(1-PR) = CDR = S/(1+S)
        ent += dlnMC + s / (1 + s) * dqof
        lnS += dlnS
        lnA += da
        lnCV += dlnCV
        lnMC += dlnMC
    return {"SCALE": np.exp(lnS), "A": np.exp(lnA), "CV": np.exp(lnCV),
            "MC_MARKUP": np.exp(lnMC), "ENTRYSLACK": np.exp(ent)}  # fmt: skip


@pytest.mark.parametrize(("qo", "firms"), [(1.5, 1.0), (0.6, 1.0), (1.4, 1.8),
                                           (2.0, 2.0)])  # fmt: skip
def test_rows_hold_where_the_tablo_goes(qo: float, firms: float) -> None:
    """The block's rows hold, to the Euler error, at the point the TABLO's
    linear equations reach (no entry: firms fixed; with entry and output in
    step: per-firm output fixed)."""
    end = _tablo_path(qo, firms)
    one = np.ones((2, 2))
    s = end["SCALE"]
    acm = end["MC_MARKUP"] / (1 + s)
    pm = _model()
    _put(pm, {"X": qo * X0, "EPS": D0, "A": end["A"], "FIRMS": firms * one,
              "QOF": qo / firms * one, "SCALE": s, "CDR": s / (1 + s),
              "CV": end["CV"], "AC_MARKUP": acm, "MC_MARKUP": end["MC_MARKUP"],
              "ENTRYSLACK": end["ENTRYSLACK"], "MKUPSLACK": 0 * one,
              "OSCALE": one})  # fmt: skip
    assert _worst(pm) < 1e-5  # Euler, 20000 steps: 2e-7 to 1.1e-6 measured


def test_shocks_on_the_fixed_only_instruments_raise() -> None:
    blk = Cournot(sector_set="sec", region_set="reg", output="X",
                  elasticity="EPS", productivity="A")  # fmt: skip
    blk.refuse_shocks({"X": {("steel", "north"): 1.0}})
    for name in ("OSCALE", "MKUPSLACK"):
        with pytest.raises(ValueError, match=f"{name}.*exact only at its base"):
            blk.refuse_shocks({name: {("steel", "north"): 1.0}})


def test_wrong_parameter_shape_raises() -> None:
    model = Model(name="bad")
    model.add_sets([ESet(name="sec", elements=SECTORS),
                    ESet(name="reg", elements=REGIONS)])  # fmt: skip
    model.add_block(_Given())
    with pytest.raises(ValueError, match="s0 is"):
        model.add_block(
            Cournot(
                values={"s0": S0[:1], "cv0": CV0, "acm0": CV0, "x0": X0},
                sector_set="sec",
                region_set="reg",
                output="X",
                elasticity="EPS",
                productivity="A",
                scale0="s0",
                cv0="cv0",
                markup0="acm0",
                output0="x0",
            )  # fmt: skip
        )
        PyomoBackend().build(model)


def test_scale_cdr_and_cv_have_no_floor() -> None:
    """GTAPCOUR databases near competition (comex_gtap: SCAL about 1e-6, CVR
    about 0 and below) start under ``LEVEL_FLOOR``; no row divides by SCALE,
    CDR or CV and GEMPACK bounds nothing, so the block bounds them not."""
    pm = _model()
    for name in ("SCALE", "CDR", "CV"):
        assert all(v.lb is None for v in getattr(pm, name).values()), name
    for name in ("FIRMS", "QOF", "AC_MARKUP", "MC_MARKUP"):
        assert all(v.lb is not None for v in getattr(pm, name).values()), name

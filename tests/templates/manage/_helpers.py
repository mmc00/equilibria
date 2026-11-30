"""One MANAGE block group alone, the other groups' variables fixed, and its rows
evaluated at a GAMS point as GAMS scales them.

``ManageTemplate.create_model(groups=...)`` does not exist yet (plan, Task 9), so
the residual tests build a ``Model`` of one group here, with a ``Given`` block
that declares every variable the group uses and no block of it declares.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.blocks import (
    factor_group,
    final_demand_group,
    institution_group,
    macro_group,
    production_group,
    reporting_group,
    trade_group,
)
from equilibria.templates.manage.calibration import (
    Calibration,
    domains_of,
    gams_cell,
    gams_key,
)
from equilibria.templates.manage.convert import (
    ConvertRows,
    levels_by_family,
    read_dict,
    read_levels,
)
from equilibria.templates.manage.data import gams_levels
from equilibria.templates.manage.residuals import block_residuals

GROUPS: dict[str, Callable[[Calibration], tuple[Block, ...]]] = {
    "production": production_group,
    "trade": trade_group,
    "final_demand": final_demand_group,
    "factors": factor_group,
    "institutions": institution_group,
    "macro": macro_group,
    "reporting": reporting_group,
}

MIN_SCALE = 1e-3  # %minScale% of the s() macro, model.inc:1206

# The floor of every residual test: GAMS's own rows at its 2015 solution are at
# most this (measured 2.79e-9, test_convert.test_solution_floor).
SOLUTION_FLOOR = 3e-9


class Given(Block):
    """Test-only block: declares the variables of other groups, fixed."""

    name: str = "Given"
    given: dict[str, Any] = {}
    domains: dict[str, tuple[str, ...]] = {}

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        for var, value in self.given.items():
            arr = np.asarray(value, dtype=float)
            variables[var] = Variable(
                name=var,
                value=arr if arr.ndim else np.atleast_1d(arr),
                domains=self.domains[var],
                domain="Reals",
                lower=arr if arr.ndim else float(arr),
                upper=arr if arr.ndim else float(arr),
            )
        return []


def _group(group: str, cal: Calibration) -> tuple[Model, tuple[Block, ...]]:
    blocks = GROUPS[group](cal)
    model = Model(name=f"manage_{group}")
    model.add_sets([ESet(name=k, elements=v) for k, v in cal.sets.items()])
    for block in blocks:
        model.add_block(block)
    return model, blocks


def declared_by(group: str, cal: Calibration) -> set[str]:
    """The variables the blocks of ``group`` declare."""
    model, _ = _group(group, cal)
    return set(model.variable_manager.list_vars())


def group_model(group: str, cal: Calibration) -> Any:
    """Pyomo model of the blocks of ``group``, every variable they use and no
    block of the group declares fixed at the calibrated base (another group's
    lag ``<var>_lag`` at last year's level)."""
    model, blocks = _group(group, cal)
    others = sorted(
        {u for b in blocks for u in b.uses} - set(model.variable_manager.list_vars())
    )
    levels = {**cal.base, **cal.lag}
    model.add_block(
        Given(
            given={n: levels[n] for n in others},
            domains={n: domains_of(n.removesuffix("_lag")) for n in others},
        )
    )
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def put_levels(pm: Any, cal: Calibration, arrays: Mapping[str, np.ndarray]) -> None:
    """Set every cell of every variable of ``pm`` named in ``arrays``."""
    for name, arr in arrays.items():
        var = pm.find_component(name)
        if var is None:
            continue
        arr = np.asarray(arr, dtype=float)
        if not domains_of(name):
            var.set_value(float(arr.reshape(-1)[0]), skip_validation=True)
            continue
        labels = [cal.sets[d] for d in domains_of(name)]
        for pos in np.ndindex(arr.shape):
            key = tuple(labels[k][i] for k, i in enumerate(pos))
            cell = var[key[0] if len(key) == 1 else key]
            # a fixed cell of another group may move to its 2015 value
            cell.set_value(float(arr[pos]), skip_validation=True)


# rows GAMS does not scale (model.inc:1582, 2704, 2711-2712, 2718-2719,
# 2244-2257)
UNSCALED = frozenset({"e_ElecMix", "e_pe", "e_uh", "e_mmuh", "e_xakShr"})

# rows scaled by %s1% /max(1e-5, x.l(t-1)*%scaleMult%), no abs (model.inc:2216-2232)
CDE_SCALED = {"e_cdeInt": "cdeInt", "e_consScale": "consScale"}
CDE_MIN_SCALE = 1e-5

# rows whose s() names another variable when the elasticity of the good is
# +Inf (model.inc:2668, 2679, 2689, 2711): {family: (elasticity, variable)}
INFINITE_SCALE = {
    "e_xds": ("p_omegaX", "pd"),
    "e_eds": ("p_omegaX", "pe"),
    "e_ps": ("p_omegaX", "xs"),
    "e_pwe": ("p_etaE", None),
    "e_pwm": ("p_omegaM", None),
}


def _elasticity(
    params: Mapping[str, Mapping], name: str, key: tuple[str, ...]
) -> float:
    cells = next(v for k, v in params.items() if k.lower() == name.lower())
    return cells[key]


def _factor_scale(
    family: str,
    key: tuple[str, ...],
    base: Mapping[str, Mapping[tuple[str, ...], float]],
    params: Mapping[str, Mapping[tuple[str, ...], float]] | None,
    sets: Mapping[str, tuple[tuple[str, ...], ...]] | None,
) -> float | None:
    """The scale of a factor market row (model.inc:1592-1599, 2736-2883, 3578),
    or None for a row of another group. ``e_xfmSup`` and ``e_pfmSup`` divide by
    the variable of their branch: ``pfmSup`` for a child of a perfectly mobile
    parent (:2809), ``xfmSup`` for a perfectly mobile parent (:2849)."""
    lvl = {k.lower(): v for k, v in base.items()}
    if family == "e_xfacFp":  # %s1% /max(%minScale%, sum(vp, xfac.l)), no abs
        return max(MIN_SCALE, lvl["xfac"].get(key, 0.0))
    if family == "e_unemp":  # %s1% /max(%minScale%, sum(l, xfmSup.l)), :3581
        assert sets is not None, f"{family}: the scale needs the GAMS sets"
        labour = {e for (e,) in _set(sets, "l")} & {e for (e,) in _set(sets, "actFmp")}
        total = sum(lvl["xfmsup"].get((f, f, "sumInst", ""), 0.0) for f in labour)
        return max(MIN_SCALE, total)
    if family not in ("e_xfmSup", "e_pfmSup"):
        return None
    assert params is not None and sets is not None, f"{family}: needs params, sets"
    omega = next(v for k, v in params.items() if k.lower() == "p_omegafmp")
    node, fac, inst, vf = key
    if family == "e_pfmSup":
        var = "xfmsup" if omega.get((node, vf), 0.0) == math.inf else "pfmsup"
    else:
        parents = [q for c, q, f in _set(sets, "fmNesting") if c == node and f == fac]
        mobile = any(omega.get((q, vf), 0.0) == math.inf for q in parents)
        var = "pfmsup" if mobile and node != fac else "xfmsup"
    return max(MIN_SCALE, abs(lvl[var].get(key, 0.0)))


# groups E-G: the variable each row's s() names, at its own key
# (model.inc:1603-2149, 2618-2638); e_rowtransfers is scaled by the
# instrument, at its first index (s(rowtransfers,'inst,t-1'), :1940)
INSTITUTION_SCALE: dict[str, str] = {
    "e_yh": "yh", "e_yhDsp": "yhDsp", "e_savh": "savh", "e_pindh": "pindh",
    "e_hhtr": "totTr", "e_yfh": "yf", "e_entrY": "entrY", "e_savEntr": "savEntr",
    "e_entrTr": "totTr", "e_dtransfers": "transfers", "e_ygPit": "ygPit",
    "e_ygCit": "ygCit", "e_ygPaf": "ygPaf", "e_ygTot": "ygTot", "e_ygov": "ygov",
    "e_gtax": "gtax", "e_govTr": "totTr", "e_primaryBalance": "primaryBalance",
    "e_fiscalBalance": "fiscalBalance", "e_govBalance": "govBalance",
    "e_rgovBalance": "govBalance", "e_FundT": "FundT", "e_FundP": "FundP",
    "e_FundPriceD": "FundPriceD", "e_FundG": "FundG", "e_FundPrice": "FundT",
    "e_FundF": "FundF", "e_debtNew": "debtNew", "e_DebtStk": "debtStk",
    "e_DebtStkT": "debtStkT", "e_debtPay": "debtPay",
    "e_debtInterest": "debtInterest", "e_debtPrincipal": "debtPrincipal",
    "e_avgDebtInt": "avgDebtInt",
}  # fmt: skip
# rows with no s(): e_aps, e_debtGDP (:1652, 2112) and the rate rows (:2618-2638)
INSTITUTION_UNSCALED = frozenset(
    {"e_aps", "e_debtGDP", "e_tPit", "e_tCIT", "e_tVat", "e_tPaf"}
)


def _institution_scale(
    family: str, key: tuple[str, ...], base: Mapping[str, Mapping]
) -> float | None:
    """The scale of a row of groups E-G, or None for a row of another group.
    ``e_interest`` and ``e_debtNewT`` divide by ``max(1e-3, debtNewT.l(t-1),
    1e-2·|ygov.l(t-1)|)`` (no abs on debtNewT, :2078, 2149); the yg streams by
    ``yg`` at their own label (:1690-1807)."""
    lvl = {k.lower(): v for k, v in base.items()}
    if family in INSTITUTION_UNSCALED:
        return 1.0
    if family in ("e_interest", "e_debtNewT"):
        new, gov = lvl["debtnewt"].get((), 0.0), lvl["ygov"].get((), 0.0)
        return max(MIN_SCALE, new, 1e-2 * abs(gov))
    if family.startswith("e_ygTot") and family != "e_ygTot":
        return max(MIN_SCALE, abs(lvl["yg"].get(key, 0.0)))
    if family == "e_rowtransfers":
        return max(MIN_SCALE, abs(lvl["rowtransfers"].get(key[:1], 0.0)))
    var = INSTITUTION_SCALE.get(family)
    if var is None:
        return None
    return max(MIN_SCALE, abs(lvl.get(var.lower(), {}).get(key, 0.0)))


# groups H, J, K: the variable each row's s() names, at its own key
# (model.inc:1985-2205, 2918, 3148-3364, 3558); e_inv by yf, e_grK by prodInv,
# e_pexp and e_pimp by the nominal aggregate, e_rshrGDPGov by xfd
MACRO_SCALE: dict[str, str] = {
    "e_inv": "yf", "e_prodInv": "prodInv", "e_kstocke": "kstocke", "e_rorc": "rorc",
    "e_rore": "rore", "e_kaps": "kaps", "e_kstock": "kstock", "e_grK": "prodInv",
    "e_trent": "trent", "e_totexp": "totExp", "e_rtotexp": "rTotExp",
    "e_pexp": "totExp", "e_totimp": "totimp", "e_rtotimp": "rtotimp",
    "e_pimp": "totimp", "e_gdpmp": "gdpmp", "e_rgdpmp": "rgdpmp",
    "e_rshrGDPGov": "xfd", "e_BOT": "bot", "e_popAge": "popAge",
    "e_Birth": "popAge", "e_pop": "pop", "e_hpop": "hpop",
}  # fmt: skip
# rows with no s() (model.inc:1674, 2032, 2047, 2904, 3018, 3274, 3345, 3365)
MACRO_UNSCALED = frozenset(
    {"e_ror", "e_depr", "e_atCap", "e_trentAvg", "e_pgdpmp", "e_BOTGdp", "e_cpi",
     "e_deprate"}
)  # fmt: skip


def _macro_scale(
    family: str, key: tuple[str, ...], base: Mapping[str, Mapping]
) -> float | None:
    """The scale of a row of groups H-K, or None for a row of another group.
    ``e_savf`` divides by ``(|totImp.l + totExp.l|·0.5)`` and ``e_walras`` by
    ``|bot.l| + |savf.l·er.l|``, at least 1e-3 (model.inc:3152, 3192)."""
    lvl = {k.lower(): v for k, v in base.items()}

    def at(name: str, cell: tuple[str, ...] = ()) -> float:
        return lvl[name.lower()].get(cell, 0.0)

    if family in MACRO_UNSCALED:
        return 1.0
    if family == "e_savf":
        return max(MIN_SCALE, abs(at("totimp") + at("totExp")) * 0.5)
    if family == "e_walras":
        return max(MIN_SCALE, abs(at("bot")) + abs(at("savf") * at("er")))
    var = MACRO_SCALE.get(family)
    if var is None:
        return None
    return max(MIN_SCALE, abs(at(var, key)))


# groups L and M: the variable each row's s() names, at its own key
# (model.inc:3278-3500, 3589); e_emiProd by emiXP, e_rgdppc by rgdpmp (no key)
REPORTING_SCALE: dict[str, str] = {
    "e_emiComm": "emiComm", "e_emiFact": "emiFact", "e_emiProd": "emiXP",
    "e_emiSecA": "emiSecA", "e_emiTot": "emiTot", "e_emiGHG": "emiGHG",
    "e_emiInv": "emiInv", "e_emiInt": "emiInt", "e_dCarbon": "dCarbon",
    "e_lCovArea": "lCovArea", "e_ggdppc": "rgdppc", "e_gdpfc": "gdpfc",
    "e_rgdpfc": "rgdpfc", "e_SectTot": "SectTot",
}  # fmt: skip
# rows with no s() (model.inc:3299-3310, 3349-3360, 3486, 3594-3610)
REPORTING_UNSCALED = frozenset(
    {"e_pgdpfc", "e_rshrGDP", "e_nshrGDP", "e_GdpCompShr", "e_GdpCompShrX",
     "e_GdpCompShrM", "e_builtUpArea", "e_SectShr", "e_nrgInt", "e_elyInt",
     "e_dummy"}
)  # fmt: skip


def _reporting_scale(
    family: str, key: tuple[str, ...], base: Mapping[str, Mapping]
) -> float | None:
    """The scale of a row of groups L and M, or None for a row of another
    group."""
    lvl = {k.lower(): v for k, v in base.items()}
    if family in REPORTING_UNSCALED:
        return 1.0
    if family == "e_rgdppc":  # s(rgdpmp,'t-1'), :3279
        return max(MIN_SCALE, abs(lvl["rgdpmp"].get((), 0.0)))
    var = REPORTING_SCALE.get(family)
    if var is None:
        return None
    return max(MIN_SCALE, abs(lvl.get(var.lower(), {}).get(key, 0.0)))


def _set(sets: Mapping[str, tuple], name: str) -> tuple:
    return next(v for k, v in sets.items() if k.lower() == name.lower())


def row_divisor(
    family: str,
    key: tuple[str, ...],
    base: Mapping[str, Mapping[tuple[str, ...], float]],
    params: Mapping[str, Mapping[tuple[str, ...], float]] | None = None,
    sets: Mapping[str, tuple[tuple[str, ...], ...]] | None = None,
) -> float:
    """GAMS's row scale of ``family(key)`` (GAMS key, vintage included): the
    2014 level of the variable its ``s()`` names, at least 1e-3
    (``model.inc:1198-1217``; the production rows at model.inc:1253-1480, 2997,
    the make matrix and trade at 1528-1582, 2499-2719). A trade row's scale
    depends on its branch, so it needs the GAMS ``params``."""
    if family == "e_px":  # %s1% /max(%minScale%, xp.l(a,t-1)*px.l(a,t-1)), :1457
        (a,) = key
        return max(MIN_SCALE, base["xp"].get((a,), 0.0) * base["px"].get((a,), 0.0))
    if family == "e_p":  # %s1% /max(%minScale%, chip.l(a,i,t-1)*p.l(a,i,t-1)), :1553
        return max(MIN_SCALE, base["chiP"].get(key, 0.0) * base["p"].get(key, 0.0))
    if family in UNSCALED:
        return 1.0
    factor = _factor_scale(family, key, base, params, sets)
    if factor is not None:
        return factor
    institution = _institution_scale(family, key, base)
    if institution is not None:
        return institution
    macro = _macro_scale(family, key, base)
    if macro is not None:
        return macro
    reporting = _reporting_scale(family, key, base)
    if reporting is not None:
        return reporting
    if family in CDE_SCALED:
        return max(CDE_MIN_SCALE, base[CDE_SCALED[family]].get(key, 0.0))
    if family in INFINITE_SCALE:
        assert params is not None, f"{family}: the scale needs the GAMS params"
        elasticity, other = INFINITE_SCALE[family]
        if _elasticity(params, elasticity, key) == float("inf"):
            if other is None:
                return 1.0
            return max(MIN_SCALE, abs(base.get(other, {}).get(key, 0.0)))
    var, cell = {
        "e_xfac": ("xfac", key),
        "e_pxfac": ("pxfac", key),
        "e_pxfacInd": ("pxfac", key),
        "e_pap": ("pxfac", key),
        "e_xap": ("xa", key),
        "e_lambdaxfac": ("lambdaxfac", key),
        "e_pp": ("pp", key),
        "e_xpNew": ("xp", key[1:2]),
        "e_yieldLnd": ("xp", key),
        # make matrix (the branches of GHA: p_omegaP = p_sigmaS = +Inf)
        "e_x": ("p", key),
        "e_xp": ("pp", key),
        "e_xs": ("xs", key),
        # trade (finite branches of e_xds, e_eds, e_ps, e_pwe)
        "e_pma": ("pma", key),
        "e_pda": ("pda", key),
        "e_xat": ("xat", key),
        "e_xdd": ("xd", key),
        "e_xm": ("xm", key),
        "e_pa": ("pa", key),
        "e_paf": ("paf", key),
        "e_xds": ("xd", key),
        "e_eds": ("xe", key),
        "e_ps": ("ps", key),
        "e_pwe": ("xe", key),
        # final demand (model.inc:2238-2435)
        "e_xakh": ("xak", key),
        "e_pfh": ("pf", key),
        "e_xakf": ("xak", key),
        "e_pf": ("pf", key),
        "e_xak": ("xak", key),
        "e_pxak": ("pxak", key),
        "e_xaoa": ("xa", key),
        "e_yf": ("yf", key),
        # factor markets (model.inc:1592-1599, 2877, 3116)
        "e_pfmSupD": ("pfmSup", key),
        "e_pxfac_preTax": ("pxfac", key),
        "e_facty": ("facty", key),
        "e_kapy": ("kapy", key),
    }[family]
    return max(MIN_SCALE, abs(base.get(var, {}).get(cell, 0.0)))


def gams_rows(
    pm: Any,
    families: Iterable[str],
    base: Mapping[str, Mapping[tuple[str, ...], float]],
    params: Mapping[str, Mapping[tuple[str, ...], float]] | None = None,
    sets: Mapping[str, tuple[tuple[str, ...], ...]] | None = None,
) -> dict[str, dict[tuple[str, ...], float]]:
    """``{family: {GAMS key: residual / GAMS's row scale}}``."""
    out: dict[str, dict[tuple[str, ...], float]] = {}
    for fam, rows in block_residuals(pm, families).items():
        out[fam] = {}
        for key, r in rows.items():
            # a scalar row (e_kapy) is Pyomo's index None, GAMS's ()
            plain = () if key == (None,) else tuple(str(k) for k in key)
            gkey = gams_key(fam, plain)
            out[fam][gkey] = r / row_divisor(fam, gkey, base, params, sets)
    return out


def shaken(run_dir: Path, gms: str) -> dict[int, float]:
    """Every column of the CONVERT file ``gms`` moved off its level by a fixed
    pattern: ``v·(1 + 0.05·sin j)``, and ``0.01·cos j`` where ``v`` is 0. A point
    where no row of a family holds, to compare the rows' forms, not their zeros."""
    names = read_dict(run_dir / "gha2015_dict.txt")
    levels = read_levels(run_dir / gms)
    out: dict[int, float] = {}
    for j in range(1, len(names.cols) + 1):
        v = levels.get(j, 0.0)
        out[j] = v * (1 + 0.05 * math.sin(j)) if v else 0.01 * math.cos(j)
    return out


def convert_point(
    run_dir: Path,
    bau_path: Path,
    gms: str,
    levels: Mapping[int, float] | None = None,
) -> dict[str, dict]:
    """The 2015 point of a CONVERT file (``gha2015_scalar.gms``: GAMS's start),
    or of ``levels`` over its columns: the free columns, and every other cell at
    its 2015 GDX level (the cells GAMS held fixed, constants in the CONVERT
    rows)."""
    names = read_dict(run_dir / "gha2015_dict.txt")
    if levels is None:
        levels = read_levels(run_dir / gms)
    point = {k: dict(v) for k, v in levels_by_family(names, levels).items()}
    free = {(f, i[:-1]) for f, i in names.cols}
    for name, cells in gams_levels(bau_path, "2015").items():
        for key, v in cells.items():
            if (name, key) not in free:
                point.setdefault(name, {})[key] = v
    return point


def base_columns(run_dir: Path, data: Any) -> dict[int, float]:
    """Every CONVERT column at its 2014 level (``data.base``, solve units): the
    2014 base point in GAMS's 2015 rows, as Task 2 measured them."""
    names = read_dict(run_dir / "gha2015_dict.txt")
    base = {k.lower(): v for k, v in data.base.items()}
    return {
        j: base.get(fam.lower(), {}).get(idx[:-1], 0.0)
        for j, (fam, idx) in enumerate(names.cols, start=1)
    }


def convert_rows(
    run_dir: Path,
    gms: str,
    families: Iterable[str],
    levels: Mapping[int, float] | None = None,
) -> dict[tuple[str, tuple[str, ...]], float]:
    """GAMS's own rows of ``families`` at the point of the CONVERT file ``gms``,
    or at ``levels`` (``{(family, GAMS key): residual}``, GAMS's row scaling)."""
    names = read_dict(run_dir / "gha2015_dict.txt")
    if levels is None:
        levels = read_levels(run_dir / gms)
    rows = ConvertRows.from_gms(run_dir / gms).residuals(levels)
    keep = set(families)
    return {
        (f, i[:-1]): r for (f, i), r in zip(names.rows, rows, strict=True) if f in keep
    }


def stepped(template: Any, recipe: Any = None) -> Any:
    """``template``'s model with every step before the solve run, period by
    period, and nothing solved: the 2015 start point the solver would get
    (under ``recipe``, the template's by default)."""
    from equilibria.core.recipe import StepContext

    recipe = recipe or template.default_recipe()
    model = template.build(recipe.names)
    for period in recipe.periods:
        ctx = StepContext(
            model=model,
            template=template,
            recipe=recipe,
            period=period,
            prior=recipe.prior(period),
        )
        for step in recipe.plan(period).before:
            step(ctx)
    return model

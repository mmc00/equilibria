"""Fix a shock on a registered instrument (ShockBlock), only in the shock period.

It is the same as GAMS `x.fx(..., 'shock') = v`: the instrument is a Var fixed in
the 3 periods and the driver does not free or reseed it
(``_exogenous_instruments``). A GEMPACK percent shock is written with
``shocks.apply_shock``, which calls this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from equilibria.blocks.gtap.periods import CHECK, PERIODS, SHOCK, as_key

# Rows that read each instrument. Its cell for the period must be live: if not, the
# shock does not enter the model and the solve still gives code=1 (e.g. ``aft`` of
# a factor with ``xftflag<=0``, where eq_xfteq is not generated).
INSTRUMENT_EQS: dict[str, tuple[str, ...]] = {
    "lambdava": ("eq_va", "eq_pxeq"),
    "aft": ("eq_xfteq",),
    # Only the rows with the SAME index as the instrument. Under ifSUB eq_pmeq and
    # eq_pfaeq are off (the tax enters through the M_* macros): the cell is
    # rejected with a clear error instead of being lost, unless an INLINE_EQS
    # row reads it.
    "imptx": ("eq_pmeq",),
    "prdtx_rai": ("eq_pp_rai",),
    "fcttx": ("eq_pfaeq",),
    "dintx_tgt": ("eq_dintxeq",),
    "mintx_tgt": ("eq_mintxeq",),
    "kappaf": ("eq_pfyeq",),
    "exptx": ("eq_pefobeq",),
    "pop": ("eq_us", "eq_ug"),
    "lambdaf": ("eq_xfeq",),
    "axp": ("eq_pxeq",),
    "lambdam": ("eq_xweq",),
    # Under ifSUB eq_xmgm is off (M_XMGM inline): the cell is rejected.
    "lambdamg": ("eq_xmgm",),
    "pnum": ("eq_pnum",),
}

# Under ifSUB the INSTRUMENT_EQS row is off and the instrument enters inline (M_*
# macro) in another row of the same cell: M_PM takes imptx to eq_xweq.  It counts
# only if that live row READS the Var (under ifSUB=0 eq_xweq reads pm, not imptx).
INLINE_EQS: dict[str, tuple[str, ...]] = {
    "imptx": ("eq_xweq",),
}

# Tax rates: the bound is the power 1+t > 0 (a subsidy, t<0, is valid).
# The rest are shifters or endowments: value > 0.
TAX_INSTRUMENTS = frozenset(
    {"imptx", "prdtx_rai", "fcttx", "dintx_tgt", "mintx_tgt", "exptx"}
)
# kappaf is the income tax rate: the power is 1/(1-kappaf), so the bound is
# kappaf < 1 (kappaf<0, a subsidy, is valid).
INCOME_TAX_INSTRUMENTS = frozenset({"kappaf"})

# Shocks go only to the SHOCK period: the driver does not detect a shock in
# 'check'/'base' (it would add the tariff) and the F3.5 base->check copy would
# overwrite it.


def instrument_cell(idx: Any) -> tuple:
    """The cell of an instrument index, without the period (SP or multiperiod)."""
    k = as_key(idx)
    if k and k[-1] in PERIODS:
        k = k[:-1]
    return k


def is_free_cell(idx: Any, libres: frozenset | set) -> bool:
    """True if cell ``idx`` is one of those freed by an ``@overwrite`` hook and its
    period is the shock (or it has no period: the one-period model). In base and
    check the standard closure applies: the cell stays fixed."""
    k = as_key(idx)
    if k and k[-1] in PERIODS and k[-1] != SHOCK:
        return False
    return instrument_cell(k) in libres


def _never(_idx: Any) -> bool:
    return False


def _always(_idx: Any) -> bool:
    return True


def period_key(index: tuple, period: str) -> Any:
    """Key of cell ``index`` in ``period``: ``(*index, period)``, or just ``period``
    if the instrument has no indices (``pnum``, indexed only by t: Pyomo does not
    accept a one-element tuple as a key)."""
    return (*index, period) if index else period


def exogenous_test(m: Any, name: str) -> Callable[[Any], bool]:
    """For Var ``name`` of ``m``: a function ``idx -> is an exogenous instrument``.

    A registered instrument (``_exogenous_instruments``) is exogenous —fixed per
    period, the driver does not free or reseed it— except in the cells that an
    ``@overwrite`` hook made endogenous (``_endogenous_instrument_cells``): those
    are one more variable, only in the shock (``is_free_cell``). It is resolved
    once per Var, not per cell.
    """
    if name not in getattr(m, "_exogenous_instruments", frozenset()):
        return _never
    libres = (getattr(m, "_endogenous_instrument_cells", None) or {}).get(name)
    if not libres:
        return _always
    return lambda idx: not is_free_cell(idx, libres)


def is_exogenous(m: Any, name: str, idx: Any) -> bool:
    """True if cell ``idx`` of ``name`` is an exogenous instrument."""
    return exogenous_test(m, name)(idx)


def _labels(component: Any, region: str | None, *, live: bool = False) -> list:
    """Second index of the 'shock' cells of ``region`` (only active ones if live)."""
    if component is None:
        return []
    return sorted(
        {
            k[1]
            for k in component
            if k[0] == region and k[-1] == SHOCK and (not live or component[k].active)
        }
    )


def _read_inline(m: Any, name: str, idx: tuple) -> bool:
    """True if a live row of ``INLINE_EQS[name]`` at ``idx`` reads ``name[idx]``."""
    from pyomo.core.expr.visitor import identify_variables

    var = getattr(m, name)[idx]
    for eq_name in INLINE_EQS.get(name, ()):
        eq = getattr(m, eq_name, None)
        if eq is None or idx not in eq or not eq[idx].active:
            continue
        if any(v is var for v in identify_variables(eq[idx].body)):
            return True
    return False


def check_instrument_cell(m: Any, name: str, index: tuple) -> None:
    """ValueError if cell ``name[*index, 'shock']`` cannot take a shock.

    It fails if the cell does not exist (naming the valid indices of that region),
    if no live row of ``INSTRUMENT_EQS`` (or of ``INLINE_EQS``) reads it, or if it
    is ``aft`` with ``xft``
    fixed (the solver would deactivate eq_xfteq). In all three cases the shock
    would be lost with code=1.
    """
    var = getattr(m, name, None)
    idx = period_key(index, SHOCK)
    region = index[0] if index else None
    if var is None or idx not in var:
        raise ValueError(
            f"{name}{idx} does not exist. Valid for {region}: {_labels(var, region)}"
        )
    for eq_name in INSTRUMENT_EQS.get(name, ()):
        eq = getattr(m, eq_name, None)
        if eq is None or idx not in eq or not eq[idx].active:
            if _read_inline(m, name, idx):
                continue
            raise ValueError(
                f"{name}{idx}: {eq_name}{idx} does not exist or is inactive, the "
                "shock would not enter the model. Live for "
                f"{region}: {_labels(eq, region, live=True)}"
            )
    if name == "aft" and m.xft[idx].fixed:
        raise ValueError(
            f"aft{idx}: xft{idx} is fixed; the solver would deactivate eq_xfteq "
            "and the shock would be lost"
        )


def check_shock_cell(m: Any, name: str, index: tuple) -> None:
    """ValueError if ``name[*index, 'shock']`` cannot take a shock: the name is not
    a registered instrument, the cell is endogenous (@overwrite) or no live row
    reads it (``check_instrument_cell``)."""
    registered = getattr(m, "_exogenous_instruments", frozenset())
    if name not in registered:
        raise ValueError(
            f"{name!r} is not a registered instrument; registered: {sorted(registered)}"
        )
    if not is_exogenous(m, name, period_key(index, SHOCK)):
        raise ValueError(
            f"{name}{tuple(index)} is endogenous (@overwrite): it cannot take a shock"
        )
    check_instrument_cell(m, name, index)


def check_shock_value(name: str, index: tuple, new: float, check: float) -> None:
    """ValueError if ``new`` is outside the domain of ``name`` (> 0; for a tax,
    1 + t > 0; for kappaf, 1 - kappaf > 0) or if it equals the ``check`` value of
    the cell: a shock that changes nothing is not seen (``shocks.shock_of``) and
    the driver would apply the default +10% tariff instead."""
    idx = period_key(index, SHOCK)
    if new == check:
        raise ValueError(
            f"{name}{idx} = {new} is its check value: no change, so the driver would "
            "see no shock and apply its default +10% tariff instead"
        )
    if name in TAX_INSTRUMENTS:
        if not 1.0 + new > 0.0:
            raise ValueError(f"{name}{idx} = {new}: the tax power 1 + t must be > 0")
    elif name in INCOME_TAX_INSTRUMENTS:
        if not 1.0 - new > 0.0:
            raise ValueError(f"{name}{idx} = {new}: 1 - kappaf must be > 0")
    elif not new > 0.0:
        raise ValueError(f"{name}{idx} = {new}: must be > 0")


def fix_instrument_shock(
    m: Any,
    name: str,
    index: tuple,
    *,
    factor: float | None = None,
    value: float | None = None,
) -> float:
    """Fix ``name[*index, 'shock']`` at ``value`` or at ``factor`` x its ``'check'``
    value (the benchmark: applying the same shock twice gives the same as once).

    Returns the value fixed. ValueError if not exactly one of factor/value is
    given, or in the cases of ``check_shock_cell`` and ``check_shock_value``.
    """
    from pyomo.environ import value as _v

    if (factor is None) == (value is None):
        raise ValueError("give exactly one of factor/value")
    check_shock_cell(m, name, index)
    var = getattr(m, name)
    check = float(_v(var[period_key(index, CHECK)]))
    if value is not None:
        new = float(value)
    else:
        assert factor is not None  # exactly one of factor/value, checked above
        new = check * float(factor)
    check_shock_value(name, index, new, check)
    var[period_key(index, SHOCK)].fix(new)
    return new

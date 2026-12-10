"""``shock`` of the GTAP v7 door: a shock in GEMPACK names, checked before any build."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
from equilibria.templates.gtap.gtap_parameters import GTAPParameters
from equilibria.templates.gtap.instrument_names import (
    gempack_instruments,
    to_equilibria,
)
from equilibria.templates.gtap.unemployment import check_fixed_real_wage

# GEMPACK set -> equilibria set of GTAP v7
# below this a % change is no change (two names that cancel leave ~1e-15)
_ZERO = 1e-12
_GEMPACK_SET = {"REG": "r", "COMM": "i", "ACTS": "a", "ENDW": "f", "MARG": "m"}


def shock(
    gempack: Mapping[str, Mapping[Any, float]],
    params: GTAPParameters,
    closure: GTAPClosureConfig,
) -> dict[str, dict[tuple[str, ...], float]]:
    """``gempack`` (``{GEMPACK variable: {cell: % change}}``) as the exercise's shock,
    in equilibria names, after checking it: every variable is a shockable GTAP v7
    instrument, every label is a member of its set and every cell is exogenous in
    ``closure``. A one-index cell can be a plain string (``{"pop": {"USA": 1.0}}``);
    names and labels take any case. A variable over fewer sets than its instrument
    (``tm(i,d)``, ``atd(d)``) reaches every route of the data with a flow; two names on
    one cell (``tm`` and ``tms``) compound, as % changes of the same power do. An
    unknown variable, a wrong label, a cell that reaches nothing or an endogenous cell
    is a ``ValueError`` that names it."""
    rows = gempack_instruments()
    sets = {k: tuple(getattr(params.sets, k)) for k in ("r", "i", "a", "f", "m")}
    sets["rp"] = sets["r"]
    unknown = sorted(v for v in gempack if v.lower() not in rows)
    if unknown:
        raise ValueError(f"gtap: no GTAP v7 instrument {unknown} in GEMPACK names")
    endogenous = _endogenous_cells(closure, params)
    out: dict[str, dict[tuple[str, ...], float]] = {}
    seen: dict[
        tuple[str, tuple[str, ...]], str
    ] = {}  # (GEMPACK name, cell) -> as typed
    for var, cells in gempack.items():
        row = rows[var.lower()]
        if row.index is None or row.equilibria is None:
            raise ValueError(f"gtap: {var} is not a shockable instrument: {row.reason}")
        instrument = row.equilibria
        for cell, pct in cells.items():
            raw = tuple(cell) if isinstance(cell, tuple) else (cell,)
            name = f"{var}({','.join(raw)})"
            if len(raw) != len(row.dims):
                raise ValueError(
                    f"gtap: {name} has {len(raw)} indices; {var} is over "
                    f"{', '.join(row.dims)}"
                )
            key = tuple(
                _member(label, d, sets[_GEMPACK_SET[d]], name)
                for label, d in zip(raw, row.dims, strict=True)
            )
            reached = to_equilibria(row, key, sets)
            if any(isinstance(x, str) and x.startswith("*") for x in row.index):
                reached = [c for c in reached if _has_flow(params, instrument, c)]
            if not reached:
                raise ValueError(
                    f"gtap: {name} reaches no cell with a flow in the data"
                )
            target = out.setdefault(instrument, {})
            for c in reached:
                if (instrument, c) in endogenous:
                    raise ValueError(
                        f"gtap: {name} is not exogenous in the {closure.name} closure "
                        f"({instrument}{c} is free): only exogenous cells can be "
                        "shocked"
                    )
                if (var.lower(), c) in seen:
                    raise ValueError(
                        f"gtap: {seen[var.lower(), c]} and {name} shock {instrument}{c} "
                        "twice: one GEMPACK name takes each cell once"
                    )
                seen[var.lower(), c] = name
                old = target.get(c)
                target[c] = (
                    pct
                    if old is None
                    else 100.0 * ((1 + old / 100) * (1 + pct / 100) - 1)
                )
    # a 0 % change is a no-op in GEMPACK (and apply_shock refuses it mid-run)
    out = {
        v: kept
        for v, cells in out.items()
        if (kept := {c: x for c, x in cells.items() if abs(x) > _ZERO})
    }
    if not out:
        raise ValueError(
            "gtap: no cell changes: every % of the shock is 0, and an exercise with "
            "no shock would apply its default tariff"
        )
    return out


def _member(label: str, gempack_set: str, members: tuple[str, ...], name: str) -> str:
    """``label`` as the data spells it, or a ``ValueError`` naming it."""
    spelt = {m.lower(): m for m in members}
    if label.lower() not in spelt:
        raise ValueError(
            f"gtap: {name}: {label!r} is not in {gempack_set} {list(members)}"
        )
    return spelt[label.lower()]


def _has_flow(params: GTAPParameters, var: str, cell: tuple[str, ...]) -> bool:
    """Whether a route reached by a spreading name carries a flow in the data."""
    if var == "lambdamg":
        m, s, i, d = cell
        return params.benchmark.vtwr.get((s, i, d, m), 0.0) > 0.0
    if var in ("imptx", "exptx"):  # the model's xw_flag: VXSB > 0
        return params.benchmark.vxsb.get(cell, 0.0) > 0.0
    return True


def _endogenous_cells(
    closure: GTAPClosureConfig, params: GTAPParameters
) -> frozenset[tuple[str, tuple]]:
    """The instrument cells ``closure`` makes endogenous in the shock: the endowments
    of ``fixed_real_wage`` (``ClosureConfig.unemp``); none in the standard one."""
    cells = check_fixed_real_wage(closure.fixed_real_wage, params)
    return frozenset(("aft", c) for c in cells)

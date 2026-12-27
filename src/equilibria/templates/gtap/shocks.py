"""Apply a shock to the multiperiod model: write it in the shock block.

The shock lives in the ShockBlock: each instrument is a Var fixed per period, and
the shock is that its ``shock`` period cell differs from the ``check`` one (GAMS
``x.fx(..., 'shock') = v``). It is written before any period is prepared: by the
recipe's first step (``steps.write_exercise_shock``, the shock of ``Exercise``) or by
hand with ``apply_shock`` on a built model; the steps read it from the model
(``shock_of``).

    apply_shock(m, {"imptx": {("ROW", "MFG", "USA"): 8.6637},
                    "aft":   {("USA", "CAPITAL"): 10.0}})

Each number is the GEMPACK percent and the instrument decides the conversion to
levels (``GEMPACK_KIND``), over its check value:

  pct          direct % of the instrument (avaall, qe, afeall...)  x*(1+p)
  power        % of the power 1+t (tms, to, tpdall)                (1+t)*(1+p)-1
  power_kappa  % of the power 1/(1-kappaf) (tinc)                  1-(1-k)/(1+p)
  power_fct    % of 1+fctts+fcttx (tfe); fcttx absorbs the change

``uniform(pct)`` instead of the cell map puts ``pct`` on every cell of the
instrument that can take a shock (GEMPACK ``Shock tm = uniform 3``):

    apply_shock(m, {"imptx": uniform(3)})

With ``levels=True`` each number is the value of the cell in levels.  Applying the
same shock twice gives the same as once: the conversion starts from check.

With no shock in the model the driver applies ``apply_default_tariff``: the +10 %
tariff of Table 1 of the paper and of the gates against GAMS, written like the rest.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from equilibria.blocks.gtap.periods import CHECK, SHOCK
from equilibria.templates.gtap.instruments import (
    check_shock_cell,
    check_shock_value,
    exogenous_test,
    period_key,
)

# How the GEMPACK percent of each ShockBlock instrument is read.  The @overwrite
# targets (b.target) are factors over check: "pct".
GEMPACK_KIND: dict[str, str] = {
    "lambdava": "pct",
    "aft": "pct",
    "imptx": "power",
    "prdtx_rai": "power",
    "fcttx": "power_fct",
    "dintx_tgt": "power",
    "mintx_tgt": "power",
    "kappaf": "power_kappa",
    "exptx": "power",
    "pop": "pct",
    "lambdaf": "pct",
    "axp": "pct",
    "lambdam": "pct",
    "lambdamg": "pct",
    "pnum": "pct",
}


@dataclass(frozen=True)
class Uniform:
    """One GEMPACK percent for every shock cell of an instrument that can take a
    shock (``uniform``)."""

    pct: float

    def __post_init__(self) -> None:
        if isinstance(self.pct, bool) or not isinstance(self.pct, int | float):
            raise TypeError(f"uniform() takes a number, got {self.pct!r}")


def uniform(pct: float) -> Uniform:
    """``pct`` % on every shock cell of the instrument that can take a shock, as
    GEMPACK's ``Shock tm = uniform 3``: ``{"imptx": uniform(3)}``."""
    return Uniform(pct)


def expand_uniform(
    name: str, spec: Any, cells_of: Callable[[str], Iterable[tuple]]
) -> Any:
    """``spec`` unchanged unless it is a ``Uniform``; then ``{cell: pct}`` over
    ``cells_of(name)``. ValueError if no cell can take it."""
    if not isinstance(spec, Uniform):
        return spec
    cells = dict.fromkeys(cells_of(name), spec.pct)
    if not cells:
        raise ValueError(f"uniform({spec.pct}) on {name}: no cell can take a shock")
    return cells


# A shock: per instrument, ``{cell: %}`` or ``uniform(pct)``.
Shock = Mapping[str, Mapping[tuple, float] | Uniform]


def reject_uniform(shock: Mapping[str, Any], where: str) -> None:
    """TypeError if ``shock`` carries a ``uniform``: ``where`` reads explicit cells."""
    for name, spec in shock.items():
        if isinstance(spec, Uniform):
            raise TypeError(
                f"{where} needs explicit cells for {name}; expand uniform(...) "
                "with apply_shock first"
            )


def gempack_kind(name: str) -> str:
    """How the GEMPACK percent of ``name`` is read (see ``GEMPACK_KIND``)."""
    return GEMPACK_KIND.get(name, "pct")


def shocked(kind: str, chk: Any, f: Any, fs: Any = 0.0) -> Any:
    """The shocked value from the check one ``chk``, with ``f`` = 1+pct/100.

    Works with numbers and with GAMS expressions as text (gen_burfisher_gams.py
    uses it to write the same shock in the oracle). ``fs``: fctts of the cell.
    """
    if kind == "pct":
        return chk * f
    if kind == "power":
        return (1 + chk) * f - 1
    if kind == "power_kappa":
        return 1 - (1 - chk) / f
    if kind == "power_fct":
        return (1 + fs + chk) * f - 1 - fs
    raise ValueError(f"unknown GEMPACK kind: {kind!r}")


def _level(m: Any, name: str, cell: tuple, pct: float) -> float:
    """Level value of ``name[*cell, 'shock']`` for the GEMPACK percent ``pct``."""
    from pyomo.environ import value

    g = 1.0 + float(pct) / 100.0
    if not g > 0.0:
        raise ValueError(f"{name}{cell}: {pct}% — a GEMPACK change must be > -100%")
    chk = float(value(getattr(m, name)[period_key(cell, CHECK)]))
    kind = gempack_kind(name)
    fs = 0.0
    if kind == "power_fct":
        # The power is 1+fctts+fcttx and fctts does not move.
        fctts = getattr(m, "_fctts", None)
        if fctts is None:
            raise ValueError(
                f"{name}{cell}: the model carries no fctts (build_block_model)"
            )
        fs = float(fctts.get(cell, 0.0))
    return float(shocked(kind, chk, g, fs))


def apply_shock(
    m: Any, shock: Shock, *, levels: bool = False
) -> dict[str, dict[tuple, float]]:
    """Write ``shock`` ({instrument: {cell: %}}) in the shock period of ``m``.

    All or nothing: it validates and converts ALL cells before fixing any, so an
    error does not leave the model with half a shock.  Returns the level values
    fixed.  ValueError if an instrument is not registered, if a cell does not
    exist, is endogenous or no live row reads it, if a % is not > -100, if a
    value is outside the domain of the instrument, or if it leaves the cell at its
    check value (a 0%: the driver would see no shock and apply its +10% tariff).
    """
    from pyomo.environ import value

    def cells_of(name: str) -> Iterator[tuple]:
        if name not in getattr(m, "_exogenous_instruments", frozenset()):
            check_shock_cell(m, name, ())  # raises: not a registered instrument
        for k in getattr(m, name):
            kt = k if isinstance(k, tuple) else (k,)
            if kt[-1] == SHOCK and _can_take_shock(m, name, kt[:-1]):
                yield kt[:-1]

    out: dict[str, dict[tuple, float]] = {}
    for name, spec in shock.items():
        if levels and isinstance(spec, Uniform):
            raise ValueError(f"uniform({spec.pct}) on {name} is a percent, not a level")
        cells = expand_uniform(name, spec, cells_of)
        for cell, x in cells.items():
            cell = tuple(cell)
            check_shock_cell(m, name, cell)  # before reading its check
            v = float(x) if levels else _level(m, name, cell, x)
            chk = float(value(getattr(m, name)[period_key(cell, CHECK)]))
            check_shock_value(name, cell, v, chk)
            out.setdefault(name, {})[cell] = v
    for name, cells in out.items():
        var = getattr(m, name)
        for cell, v in cells.items():
            var[period_key(cell, SHOCK)].fix(v)
    return out


DEFAULT_TARIFF_PCT = 10.0


def apply_default_tariff(m: Any, *, gtap_mode: bool) -> dict[str, dict[tuple, float]]:
    """Write the default +10 % tariff in ``imptx``, as GAMS fixes ``tm``.

    gtap: +10 % on the power 1+t (``GEMPACK_KIND``) on every route that some live
    row reads, the domestic diagonal included (0 -> 0.1).  altertax: the rate
    times 1.1, so a 0 rate stays 0 and that cell is not touched.  Cells that no
    row reads (no trade) take no shock: they would not enter the model.
    """
    from pyomo.environ import value

    g = 1.0 + DEFAULT_TARIFF_PCT / 100.0
    cells: dict[tuple, float] = {}
    for k in m.imptx:
        if k[-1] != SHOCK:
            continue
        cell = tuple(k[:-1])
        if not _can_take_shock(m, "imptx", cell):
            continue
        if gtap_mode:
            cells[cell] = DEFAULT_TARIFF_PCT
            continue
        chk = float(value(m.imptx[period_key(cell, CHECK)]))
        if chk != 0.0:
            cells[cell] = chk * g
    if not cells:
        raise ValueError("no imptx cell can take the default tariff")
    return apply_shock(m, {"imptx": cells}, levels=not gtap_mode)


def _can_take_shock(m: Any, name: str, cell: tuple) -> bool:
    """``check_shock_cell`` as a predicate: only its ValueError says no."""
    try:
        check_shock_cell(m, name, cell)
    except ValueError:
        return False
    return True


def _shocked_cells(m: Any, name: str) -> Iterator[tuple]:
    """'shock' indices of ``name`` whose value differs from 'check' (without the
    @overwrite endogenous cells)."""
    from pyomo.environ import value

    var = getattr(m, name, None)
    if var is None or name not in getattr(m, "_exogenous_instruments", ()):
        return
    exo = exogenous_test(m, name)
    for k in var:
        kt = k if isinstance(k, tuple) else (k,)
        if kt[-1] != SHOCK or not exo(k):
            continue
        ck = period_key(kt[:-1], CHECK)
        if ck in var and float(value(var[k])) != float(value(var[ck])):
            yield k


def shock_of(m: Any) -> list[str]:
    """Labels ``name(cell)`` of the shock block cells that differ from check: the
    shock of the model.  Empty = no shock (the driver then applies
    ``apply_default_tariff``)."""
    return [
        f"{name}{tuple(k[:-1]) if isinstance(k, tuple) else ()}"
        for name in sorted(getattr(m, "_exogenous_instruments", ()))
        for k in _shocked_cells(m, name)
    ]


def check_endowment_shock_entered(m: Any) -> None:
    """After a converged solve: RuntimeError if an endowment shock (``aft``) did
    not reach the solution.  code=1 alone does not guarantee it: if eq_xfteq had
    been switched off, xft is left loose and the solve still converges.  It
    evaluates the row ``xft = aft*(pft/pabs)**etaf`` of the shock (active or not)
    with the shocked aft; with etaf=0 it is exactly "xft moved by the shock
    factor"."""
    from pyomo.environ import value

    eq = getattr(m, "eq_xfteq", None)
    if eq is None:
        return
    for k in _shocked_cells(m, "aft"):
        if k not in eq:
            continue
        row = eq[k]
        resid = float(value(row.body)) - float(value(row.upper))
        xft = float(value(m.xft[k]))
        if abs(resid) > 1e-6 * max(1.0, abs(xft)):
            raise RuntimeError(
                f"aft{tuple(k[:-1])} = {value(m.aft[k])} but eq_xfteq{k} is off by "
                f"{resid:.3e} (xft = {xft}): the shock did not enter the solution"
            )

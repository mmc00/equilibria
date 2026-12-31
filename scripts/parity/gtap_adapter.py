"""The GTAP cases that ``triage.py`` and ``probe.py`` read, run on the common driver.

A case is (dataset, scenario). It is built as the gate that proves it builds it:
``seed_and_solve._case`` for the ``gtap7_*`` datasets, ``diff_gams_full.load_case``
for ``9x10`` and ``nus333``. It is solved from Python's own calibration, never from
the reference, so a gap against GAMS is not hidden by the start. What comes back is
a ``Point``: plain numbers of one period, the same for both backends.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "gtap"))

from equilibria.sources import has_dataset, reference  # noqa: E402

BACKENDS = ("pyomo", "family")
# Past the 3 minutes a Pyomo run may take (ADR-0014): JAX only.
FAMILY_ONLY = frozenset({"gtap7_15x10", "gtap7_20x41"})


class Scenario(NamedTuple):
    """The model mode, and the period of the run the scenario reads."""

    mode: str
    period: str


_GATE_SCENARIOS = {
    "altertax_check": Scenario("altertax", "check"),
    "altertax_shock": Scenario("altertax", "shock"),
    "gtap_check": Scenario("gtap", "check"),
    "gtap_shock": Scenario("gtap", "shock"),
}
_FULL_SCENARIOS = {
    "baseline": Scenario("gtap", "check"),
    "shock_tm10": Scenario("gtap", "shock"),
}
_GATE_DATASETS = (
    "gtap7_3x3",
    "gtap7_3x4",
    "gtap7_5x5",
    "gtap7_10x7",
    "gtap7_15x10",
    "gtap7_20x41",
)
_FULL_DATASETS = ("9x10", "nus333")
CASES: dict[str, dict[str, Scenario]] = {
    **{d: _GATE_SCENARIOS for d in _GATE_DATASETS},
    **{d: _FULL_SCENARIOS for d in _FULL_DATASETS},
}


@dataclass(frozen=True)
class Point:
    """One period of a run: levels by variable, and the rows' residuals, largest
    first (``None`` on the family backend, which keeps no row by name). ``code`` is
    the solver's status, ``None`` at the start point."""

    period: str
    levels: Mapping[str, Mapping[tuple, float]]
    residuals: list[tuple[float, str, tuple]] | None
    code: str | None

    def rows(self) -> list[tuple[float, str, tuple]]:
        """The residuals; an error where the backend has none."""
        if self.residuals is None:
            raise ValueError("the family backend gives no residual by row: use pyomo")
        return self.residuals


class _AtStart(Exception):
    """Ends the solve of the period asked for before it starts."""


def _strip(key: tuple) -> tuple:
    """GAMS names activities a_*, commodities c_*; the HAR datasets do not."""
    return tuple(
        str(k)[2:] if str(k)[1:2] == "_" and str(k)[0] in "acfr" else k for k in key
    )


class GTAPParityAdapter:
    def __init__(self, backend: str = "pyomo") -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self.backend = backend

    def enumerate_combinations(self) -> list[tuple[str, str]]:
        return [
            (dataset, scenario)
            for dataset, scenarios in CASES.items()
            if has_dataset(dataset)
            and (self.backend == "family" or dataset not in FAMILY_ONLY)
            for scenario, case in scenarios.items()
            # altertax on JAX is the altertax route's, not this recipe's
            if self.backend == "pyomo" or case.mode == "gtap"
        ]

    def period(self, dataset: str, scenario: str) -> str:
        return self._scenario(dataset, scenario).period

    def _scenario(self, dataset: str, scenario: str) -> Scenario:
        if (dataset, scenario) not in self.enumerate_combinations():
            raise ValueError(
                f"no case ({dataset!r}, {scenario!r}) on {self.backend}; "
                f"known: {self.enumerate_combinations()}"
            )
        return CASES[dataset][scenario]

    def _inputs(self, dataset: str, mode: str) -> tuple[Any, Any, str, Any]:
        """(params, closure, residual region, shock); shock ``None`` is the default
        tariff of the gates."""
        if dataset in _FULL_DATASETS:
            from diff_gams_full import load_case

            return tuple(load_case(dataset))  # type: ignore[return-value]
        from seed_and_solve import _case

        return (*_case(dataset, False, mode), None)

    # --- the points -------------------------------------------------------------
    def solved_point(self, dataset: str, scenario: str) -> Point:
        """The scenario's period, solved."""
        return self._point(dataset, scenario, solve=True)

    def start_point(self, dataset: str, scenario: str) -> Point:
        """The scenario's period as the solver receives it."""
        return self._point(dataset, scenario, solve=False)

    def _point(self, dataset: str, scenario: str, *, solve: bool) -> Point:
        from seed_and_solve import residual_tail

        from equilibria._local_refs import path_capi_src
        from equilibria.core.exercise import Exercise
        from equilibria.templates.gtap import recipe
        from equilibria.templates.gtap.template import GTAP

        case = self._scenario(dataset, scenario)
        if str(path_capi_src()) not in sys.path:
            sys.path.insert(0, str(path_capi_src()))
        params, closure, rr, shock = self._inputs(dataset, case.mode)
        pyomo = self.backend == "pyomo"
        seen: dict[str, Any] = {}

        def read(model: Any) -> None:
            seen["levels"] = {
                name: cells
                for name in model.var_names()
                if (cells := model.values(name, case.period))
            }
            seen["rows"] = residual_tail(model.pyomo, case.period) if pyomo else None

        def solver(model: Any) -> str:
            # the period being solved is the one with active rows; the driver
            # freezes it after the solve, so its rows are read here
            here = any(model.active_rows(row, case.period) for row in model.row_names())
            if here and not solve:
                # the driver takes this for a failed solve and may try again in
                # steps: the first point is the case's own
                if not seen:
                    read(model)
                raise _AtStart
            status = recipe._by_backend(model)
            if here:
                read(model)
            return status

        ex = Exercise(
            GTAP(params, closure, residual_region=rr, backend=self.backend),
            recipe.gtap_static(
                case.mode,
                solve_check=True,
                settle_only=case.period == "check",
                seed_from_prior=case.mode == "altertax",
                solver=solver,
            ),
            shock=None if case.period == "check" else shock,
        )
        code = str(ex.run()[case.period]["code"])
        return Point(case.period, seen["levels"], seen["rows"], code if solve else None)

    def calibrated_params(self, dataset: str, scenario: str) -> dict[str, dict]:
        """``{parameter: {cell: value}}`` of the blocks, as calibrated."""
        from _probe_params import extract_params

        from equilibria.templates.gtap.gtap_block_model import (
            build_block_single_period,
        )

        case = self._scenario(dataset, scenario)
        params, closure, rr, _shock = self._inputs(dataset, case.mode)
        return extract_params(
            build_block_single_period(params, params.sets, closure, rr)
        )

    # --- the reference ----------------------------------------------------------
    def reference_gdx(self, dataset: str, scenario: str) -> Path:
        """The recorded GAMS run of the case."""
        case = self._scenario(dataset, scenario)
        if dataset in _FULL_DATASETS:
            from diff_gams_full import REFERENCES

            return reference(dataset, "gams", **REFERENCES[dataset]) / "out.gdx"
        variant = {"form": "mcp", "mode": case.mode, "ifsub": 0, "fbep": "header"}
        return reference(dataset, "gams", **variant) / "out.gdx"

    def unsolved(self, dataset: str, scenario: str) -> frozenset[str]:
        """The welfare variables the run leaves out (``mute_welfare``): their gap
        against GAMS says nothing."""
        from seed_and_solve import muted_welfare_rows

        mode = self._scenario(dataset, scenario).mode
        return frozenset(r.removeprefix("eq_") for r in muted_welfare_rows(mode))

    def load_reference(
        self, gdx: Path, dataset: str, scenario: str
    ) -> dict[str, dict[tuple, float]]:
        """``{GAMS variable: {cell: level}}`` in the scenario's period, without the
        period in the cell, for the variables GAMS wrote."""
        from _diff_core import gams_levels, list_populated_vars, split_t

        period = self.period(dataset, scenario)
        out: dict[str, dict[tuple, float]] = {}
        for name in list_populated_vars(gdx):
            cells = {}
            for full, level in gams_levels(gdx, name).items():
                body, t = split_t(full)
                if t == period:
                    cells[_strip(body) if dataset != "9x10" else body] = level
            if cells:
                out[name] = cells
        return out

    def lookup(self, point: Point) -> Any:
        """``name -> (value of a cell or None, Python name)`` over ``point``, by the
        GAMS name; ``(None, None)`` for a variable Python does not have."""
        from _diff_core import build_derived, find_py_var, get_py_var_value
        from diff_gams_full import levels_view

        view = levels_view(point.levels)
        # the government's total and its price are block variables, not derived
        derived = {
            k: v for k, v in build_derived(view).items() if k not in ("pg", "xg")
        }

        def find(name: str) -> tuple[Any, str | None]:
            var, py_name = find_py_var(view, name, derived=derived)
            if var is None:
                return None, None
            return (lambda cell: get_py_var_value(var, cell)), py_name

        return find

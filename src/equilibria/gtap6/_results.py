"""``results`` and ``shock`` of the gtap6 door.

``results(ex)`` reads a solved GTAP 6.2 exercise as GEMSIM reports it: one
``DataFrame`` per GEMPACK variable and a summary by region. By default it is the
Richardson combination of the exercise's K-step path and a 2K-step path that it
runs itself (the numbers the parity tests compare with GEMSIM);
``richardson=False`` reads the K-step path alone, with its step error.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from equilibria.templates.gtap6.closure import Gtap6ClosureConfig
from equilibria.templates.gtap6.cmf import Closure, domains, expected_cells
from equilibria.templates.gtap6.data import Gtap6Data
from equilibria.templates.gtap6.parity import path_states
from equilibria.templates.gtap6.reports import Result, percent, richardson
from equilibria.templates.gtap6.reports import results as path_results
from equilibria.templates.gtap6.template import levels_shock

log = logging.getLogger(__name__)

#: summary columns, in this order, when the run reports them
SUMMARY: tuple[str, ...] = ("EV", "u", "qgdp", "qxwreg", "qiwreg")


@dataclass
class Gtap6Results:
    """% changes (or changes) of a solved exercise by GEMPACK variable.

    ``tables[var]``: one ``DataFrame`` per variable, indexed by its TABLO sets in
    TABLO order (``qxs``: ``TRAD_COMM, REG, REG``, source then destination), one
    column: ``pct`` for percent and Divisia variables, ``change`` for ordinary
    changes (``EV`` in value units). ``summary``: one row per region with
    ``EV``, ``u`` (utility), ``qgdp`` (real GDP) and ``qxwreg``/``qiwreg``
    (merchandise export and import volume). In a terminal or a notebook the
    object shows its ``summary``.
    """

    tables: dict[str, pd.DataFrame]
    summary: pd.DataFrame

    def __repr__(self) -> str:
        return repr(self.summary)

    def _repr_html_(self) -> str:
        return self.summary.to_html()


@dataclass(frozen=True)
class PathModel:
    """What ``results`` and ``shock`` need of a GTAP 6 family template (gtap6,
    gtapcour): its TABLO domains, its step-path recipe, its reports and how
    to read its data and closure from the template."""

    name: str
    domains: Callable[[], dict[str, tuple[str, ...]]]
    path: Callable[..., Any]  # (steps=K, solver=...) -> Recipe
    path_states: Callable[[Any, Any], list]
    reports: Callable[[Any, Any], Result]
    data: Callable[[Any], Any]  # template -> data with .sets()
    exogenous: Callable[[Any, Any], frozenset]  # (closure name, data)
    levels_shock: Callable[[Mapping[str, Mapping[tuple[str, ...], float]]], dict]
    closure_name: Callable[[Any], str]  # a name or a ClosureConfig -> name


def _gtap6() -> PathModel:
    from equilibria.templates.gtap6.recipe import gtap6_path

    return PathModel(
        name="gtap6",
        domains=domains,
        path=gtap6_path,
        path_states=path_states,
        reports=path_results,
        data=lambda template: template.data(),
        exogenous=expected_cells,
        levels_shock=levels_shock,
        closure_name=lambda c: c.closure if isinstance(c, Gtap6ClosureConfig) else c,
    )


def results(ex: Any, *, richardson: bool = True) -> Gtap6Results:
    """The results of the solved exercise ``ex`` (see the module docstring).

    Raises ``RuntimeError`` before ``ex.run()`` or when a period did not solve
    (``Exercise.require_solved``), and ``ValueError`` for
    ``richardson=True`` on the Fisher variant (one end-point step, no path)."""
    return read_results(ex, _gtap6(), richardson=richardson)


def read_results(ex: Any, model: PathModel, *, richardson: bool = True) -> Gtap6Results:
    """``results`` for any ``PathModel``."""
    if ex.model is None:
        raise RuntimeError("run the exercise first: ex.run()")
    ex.require_solved()
    template = ex.template
    ours = _path_result(ex, model)
    if richardson:
        if template.divisia != "tornqvist":
            raise ValueError(
                f"Richardson needs the tornqvist path, not {template.divisia!r}; "
                "use richardson=False"
            )
        ours = reports_richardson(ex, ours, model)
    return _tables(ours, model.data(template).sets(), model.domains())


def reports_richardson(ex: Any, ours_k: Result, model: PathModel) -> Result:
    """Run the 2K-step path of ``ex`` (same template, shock and blocks) with
    the backend's default solver, and combine it with the K-step result
    ``ours_k``."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap6.recipe import (
        newton_family_relative,
        newton_relative,
    )

    k = sum(1 for p in ex.recipe.periods if p.kind == "shock")
    family = ex.template.backend == "family"
    solver = newton_family_relative() if family else newton_relative()
    started = time.perf_counter()
    ex2 = Exercise(
        ex.template,
        model.path(steps=2 * k, solver=solver),
        shock=ex.shock,
        overwrite=ex.overwrite,
    )
    ex2.run()
    ex2.require_solved()
    log.info(
        "%s results: ran the 2K=%d path for Richardson in %.1f s",
        model.name,
        2 * k,
        time.perf_counter() - started,
    )
    return richardson(ours_k, _path_result(ex2, model))


def _path_result(ex: Any, model: PathModel) -> Result:
    cal = ex.template.calibration()
    return model.reports(model.path_states(ex.model, cal), cal)


def _tables(
    ours: Result, sets: dict[str, tuple[str, ...]], dom: dict[str, tuple[str, ...]]
) -> Gtap6Results:
    tables: dict[str, pd.DataFrame] = {}
    for name, (kind, raw) in ours.items():
        values = np.asarray(percent(kind, np.asarray(raw, dtype=float)))
        column = "pct" if kind in ("pct", "div") else "change"
        names = dom.get(name.lower(), ())
        if values.ndim == 0 or not names:
            tables[name] = pd.DataFrame({column: values.ravel()})
            continue
        index = pd.MultiIndex.from_product([sets[s] for s in names], names=list(names))
        tables[name] = pd.DataFrame({column: values.ravel()}, index=index)
    reg = sets["REG"]
    summary = pd.DataFrame(index=pd.Index(reg, name="REG"))
    for name in SUMMARY:
        table = tables.get(name)
        if table is not None and len(table) == len(reg):
            summary[name] = table.iloc[:, 0].to_numpy()
    return Gtap6Results(tables=tables, summary=summary)


def shock(
    gempack: Mapping[str, Mapping[Any, float]],
    data: Gtap6Data,
    closure: Closure | Gtap6ClosureConfig,
) -> dict:
    """``gempack`` (``{GEMPACK variable: {cell: % change}}``) as the exercise's
    shock, after checking it: every variable is one of GTAP 6.2's, every label
    is a member of its set and every cell is exogenous in ``closure`` (a name
    or a ``ClosureConfig``) on ``data``. A one-index cell can be a plain string
    (``{"pop": {"USA": 1.0}}``); variable names take any case. An unknown
    variable, a wrong label or an endogenous cell is a ``ValueError`` that
    names it."""
    return check_shock(gempack, data, closure, _gtap6())


def check_shock(
    gempack: Mapping[str, Mapping[Any, float]],
    data: Any,
    closure: Any,
    model: PathModel,
) -> dict:
    """``shock`` for any ``PathModel``."""
    name = model.closure_name(closure)
    dom, sets = model.domains(), data.sets()
    unknown = sorted(v for v in gempack if v.lower() not in dom)
    if unknown:
        raise ValueError(f"{model.name}: no variable {unknown} in its TABLO")
    exogenous = model.exogenous(name, data)
    out: dict[str, dict[tuple[str, ...], float]] = {}
    for var, cells in gempack.items():
        v = var.lower()
        for cell, pct in cells.items():
            key = tuple(cell) if isinstance(cell, tuple) else (cell,)
            for label, set_name in zip(key, dom[v], strict=False):
                if label not in sets[set_name]:
                    raise ValueError(
                        f"{model.name}: {var}({','.join(key)}): {label!r} is not in "
                        f"{set_name} {sets[set_name]}"
                    )
            if len(key) != len(dom[v]):
                raise ValueError(
                    f"{model.name}: {var}({','.join(key)}) has {len(key)} indices; "
                    f"{var} is over {dom[v]}"
                )
            if (v, key) not in exogenous:
                raise ValueError(
                    f"{model.name}: {var}({','.join(key)}) is not exogenous in the "
                    f"{name} closure: only exogenous cells can be shocked"
                )
            out.setdefault(v, {})[key] = pct
    return model.levels_shock(out)

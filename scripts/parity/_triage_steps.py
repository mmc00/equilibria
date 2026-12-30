"""The triage steps over plain numbers: locate the variables that differ, isolate the
worst cell of one, and check how good the start point is."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

Find = Callable[[str], tuple[Any, str | None]]
Reference = dict[str, dict[tuple, float]]


def _cell_diverges(py: float, gams: float, tol_rel: float, tol_abs: float) -> bool:
    gap = abs(py - gams)
    return gap > tol_abs and gap / max(abs(gams), 1e-30) > tol_rel


def compare(
    find: Find,
    reference: Reference,
    tol_rel: float = 1e-3,
    tol_abs: float = 1e-6,
    skip: Collection[str] = (),
) -> tuple[list[dict], list[str]]:
    """(one row per GAMS variable, the variables Python does not have). A row counts
    the ``cells`` GAMS has, how many ``match``, ``diverge`` or are ``missing`` in
    Python, and holds the ``worst`` cell with its two values."""
    rows, absent = [], []
    for name, cells in reference.items():
        if name.lower() in skip:
            continue
        value_of, py_name = find(name)
        if value_of is None:
            absent.append(name)
            continue
        row: dict[str, Any] = {
            "gams_var": name,
            "py_var": py_name,
            "cells": len(cells),
            "match": 0,
            "diverge": 0,
            "missing": 0,
            "max_rel_err": 0.0,
            "worst": None,
        }
        for key, gams in cells.items():
            py = value_of(key)
            if py is None:
                row["missing"] += 1
            elif not _cell_diverges(py, gams, tol_rel, tol_abs):
                row["match"] += 1
            else:
                row["diverge"] += 1
                rel = abs(py - gams) / max(abs(gams), 1e-30)
                if rel > row["max_rel_err"]:
                    row["max_rel_err"] = rel
                    row["worst"] = {"key": key, "py_val": py, "gams_val": gams}
        rows.append(row)
    return rows, absent


def step_locate(rows: list[dict], top_n: int = 10) -> list[dict]:
    """The variables with the most cells that differ."""
    off = [r for r in rows if r["diverge"]]
    return sorted(off, key=lambda r: r["diverge"], reverse=True)[:top_n]


def step_isolate(rows: list[dict], gams_var: str) -> dict | None:
    """The row of ``gams_var``; ``None`` when it was not compared."""
    return next((r for r in rows if r["gams_var"].lower() == gams_var.lower()), None)


def step_residuals(
    rows: list[tuple[float, str, tuple]],
    top_n: int = 20,
    tol_abs: float = 0.0,
    cell: Collection[str] = (),
) -> list[tuple[float, str, tuple]]:
    """The largest residuals over ``tol_abs``, of the equations whose index holds
    every element of ``cell``."""
    wanted = set(cell)
    return [r for r in rows if r[0] > tol_abs and wanted <= {str(k) for k in r[2]}][
        :top_n
    ]

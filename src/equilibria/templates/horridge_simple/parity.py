"""SIMPLE against GEMSIM, cell by cell (design, "Comparison with GEMSIM").

The reference of a run is its ``sl4dump.har``: one header per TABLO variable,
the cumulative percent change of every cell (``delB``: the ordinary change).
A percent variable's reference level is our own solved ``check`` level times
``1 + x/100``; ``delB``'s is ``BTOGDP(check) + delB``. Cells with a zero
``base`` level are not compared (the ID01 cells: a percent change of nothing)
and are counted.

``VARIABLES`` is the variable map of the design: TABLO name -> levels variable
and the levels index, written with ``{0}``, ``{1}``... for the TABLO indices.
It lives here, not in ``compare/maps/*_names.yaml``: the names dictionary
(ADR-0009) takes one row per equilibria family, and the tree packs several
TABLO variables into one (``z``, ``xtot``, ``xfac`` and ``xcomp`` are all
``XT``).

``xgdp`` is a Divisia index with no levels row (design, Decision 1): ``XGDP``
is computed after the shock's solve by the ``divisia_xgdp`` step (a
Tornqvist chain over 32 levels solves along the shock) and compared as any
percent variable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.sources import reference
from equilibria.templates.horridge_simple.calibration import TOP, VA, leaf
from equilibria.templates.horridge_simple.data import load_simple

# The tolerance (maintainer, 2026-12-01, after the 27-run measurement): every
# compared cell within 1e-4 percentage points AND 1e-6 relative in level, and
# every updated.har value within 2e-6 relative. Not to be loosened for a run.
# The values bound is 2e-6, not 1e-6, because GEMSIM's own updated values are
# off the exact TABLO solution by up to 1.14e-6 relative: the step emulator
# (scripts/horridge_simple/tablo_emulator.py, from the same HAR data) gives
# 1.05e-6 for USE(S1,imp,S29) in d050 ftot_fixcap, 1.03e-6 for
# USE(S30,imp,S32) in d100 fqexp_fixcap and 1.14e-6 for USE(S44,dom,S64) in
# d100 ftot_mobcap, while ours is within 6.8e-8 of it in every USE cell.
TOL_POINTS = 1e-4
TOL_REL = 1e-6
TOL_VALUES = 2e-6

# TABLO variable -> (levels variable, levels index template, kind)
VARIABLES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "delb": ("BTOGDP", (), "change"),
    "xgdp": ("XGDP", (), "pct"),
    "wgdpinc": ("GDPINC", (), "pct"),
    "wgdpexp": ("GDPEXP", (), "pct"),
    "phi": ("PHI", (), "pct"),
    "xexp": ("XEXP", ("{0}",), "pct"),
    "fqexp": ("FQEXP", ("{0}",), "pct"),
    "z": ("XT", (TOP, "{0}"), "pct"),
    "pfimp": ("PFIMP", ("{0}",), "pct"),
    "wtot": ("WTOT", ("{0}",), "pct"),
    "ftot": ("FTOT", ("{0}",), "pct"),
    "xtot": ("XT", (TOP, "{0}"), "pct"),
    "ptot": ("PT", (TOP, "{0}"), "pct"),
    "xfac_i": ("XFAC_I", ("{0}",), "pct"),
    "ffac_i": ("FFAC_I", ("{0}",), "pct"),
    "p": ("P", ("{0}.{1}",), "pct"),
    "xdem": ("XDEM", ("{0}.{1}",), "pct"),
    "pfac": ("PT", ("{0}", "{1}"), "pct"),
    "pfac_f": ("PT", (VA, "{0}"), "pct"),
    "xfac": ("XT", ("{0}", "{1}"), "pct"),
    "afac": ("AFAC", ("{0}", "{1}"), "pct"),
    "ffac": ("FFAC", ("{0}", "{1}"), "pct"),
    "pcomp": ("PT", ("{0}", "{1}"), "pct"),
    "xcomp": ("XT", ("{0}", "{1}"), "pct"),
    "x": ("X", ("{0}.{1}", "{2}"), "pct"),
}
PENDING: dict[str, str] = {}  # TABLO variables not compared yet, with why


def levels_index(template: tuple[str, ...], index: tuple[str, ...]) -> tuple:
    return tuple(t.format(*index) for t in template)


def reference_changes(dataset: str, experiment: str) -> dict[str, dict[tuple, float]]:
    """``{TABLO variable (lower case): {index: result}}`` from ``sl4dump.har``."""
    path = reference(dataset, "gemsim", experiment=experiment) / "sl4dump.har"
    out: dict[str, dict[tuple, float]] = {}
    for key, h in read_har(path).items():
        if not key.isdigit():
            continue
        name = str(h.coeff_name).strip().lower()
        arr = np.asarray(h.array, dtype=np.float64)
        sets = [tuple(str(e).strip() for e in s) for s in (h.set_elements or [])]
        if not sets:
            out[name] = {(): float(arr.reshape(-1)[0])}
            continue
        out[name] = {
            tuple(sets[d][i] for d, i in enumerate(idx)): float(arr[idx])
            for idx in np.ndindex(arr.shape)
        }
    return out


def gemsim_accuracy(dataset: str, experiment: str) -> str:
    """GEMSIM's own accuracy summary for the linearised variables: ``"n@k"``
    for each "n results are judged accurate to k figures" line."""
    path = reference(dataset, "gemsim", experiment=experiment) / "gemsim_console.txt"
    text = Path(path).read_text(errors="replace")
    block = text.split("Above is for linearised variables", 1)[0]
    block = block.rsplit("SUMMARY OF CONVERGENCE RESULTS", 1)[-1]
    found = re.findall(r"(\d+) results are judged accurate to (\d+) figures", block)
    return ", ".join(f"{n}@{k}" for n, k in found)


@dataclass
class Gap:
    """The worst cell of one metric: value, TABLO cell, ours, reference."""

    value: float = 0.0
    cell: str = ""
    ours: float = float("nan")
    ref: float = float("nan")

    def offer(self, value: float, cell: str, ours: float, ref: float) -> None:
        """Keep the cell if its gap is the largest so far. A NaN gap raises:
        ``abs(nan) > x`` is False, so it would otherwise pass unseen."""
        if math.isnan(value):
            raise ValueError(f"{cell}: the gap is NaN (ours {ours}, reference {ref})")
        if abs(value) > abs(self.value) or not self.cell:
            self.value, self.cell, self.ours, self.ref = value, cell, ours, ref


@dataclass
class RunGaps:
    """One run against GEMSIM. ``points``: our percent change minus GEMSIM's,
    in percentage points (``delB``: in its own units). ``rel``: the level
    gap over the reference level. Per variable and over the run."""

    dataset: str
    experiment: str
    points: Gap = field(default_factory=Gap)
    rel: Gap = field(default_factory=Gap)
    by_var: dict[str, tuple[Gap, Gap, int, int]] = field(default_factory=dict)
    excluded: int = 0
    compared: int = 0
    pending: dict[str, float] = field(default_factory=dict)
    values: Gap = field(default_factory=Gap)  # updated.har, relative


def compare_run(model: Any, dataset: str, experiment: str) -> RunGaps:
    """Every cell of every mapped variable of ``model`` (a run's ``PeriodModel``
    with periods ``check`` and ``shock``) against the run's ``sl4dump.har``."""
    ref = reference_changes(dataset, experiment)
    gaps = RunGaps(dataset, experiment)
    missing = set(ref) - set(VARIABLES) - set(PENDING)
    if missing:
        raise ValueError(
            f"{dataset}/{experiment}: TABLO variables not mapped {missing}"
        )
    for name, cells in ref.items():
        if name in PENDING:
            gaps.pending[name] = cells[()]
            continue
        var, template, kind = VARIABLES[name]
        pts, rel = Gap(), Gap()
        n_cmp = n_exc = 0
        for index, x in cells.items():
            key = levels_index(template, index)
            check = model.value(var, key, "check")
            shock = model.value(var, key, "shock")
            label = f"{name}({','.join(index)})" if index else name
            if kind == "change":
                level = check + x
                pts.offer((shock - check) - x, label, shock - check, x)
                rel.offer((shock - level) / abs(level), label, shock, level)
                n_cmp += 1
                continue
            if model.value(var, key, "base") == 0.0:  # zero data (ID01)
                n_exc += 1
                continue
            level = check * (1.0 + x / 100.0)
            ours = 100.0 * (shock / check - 1.0)
            pts.offer(ours - x, label, ours, x)
            rel.offer((shock - level) / level, label, shock, level)
            n_cmp += 1
        gaps.by_var[name] = (pts, rel, n_cmp, n_exc)
        gaps.compared += n_cmp
        gaps.excluded += n_exc
        if n_cmp:
            gaps.points.offer(pts.value, pts.cell, pts.ours, pts.ref)
            gaps.rel.offer(rel.value, rel.cell, rel.ours, rel.ref)
    _compare_values(model, dataset, experiment, gaps)
    return gaps


def _compare_values(model: Any, dataset: str, experiment: str, gaps: RunGaps) -> None:
    """``updated.har`` USE and FACT (values p*x) against ours: the HAR's base
    value times our ``(P*Q)(shock)/(P*Q)(check)``. Zero base values are
    skipped."""
    path = reference(dataset, "gemsim", experiment=experiment) / "updated.har"
    upd = read_har(path, select_headers=["USE", "FACT"])
    data = load_simple(dataset)
    use_new = np.asarray(upd["USE"].array, dtype=np.float64)
    fac_new = np.asarray(upd["FACT"].array, dtype=np.float64)
    nu = len(data.locusr)

    def growth(pv: str, pk: tuple, qv: str, qk: tuple) -> float:
        return (model.value(pv, pk, "shock") * model.value(qv, qk, "shock")) / (
            model.value(pv, pk, "check") * model.value(qv, qk, "check")
        )

    def offer(base: float, new: float, g: float, label: str) -> None:
        if base != 0.0:
            ours = base * g
            gaps.values.offer((ours - new) / new, label, ours, new)

    for c_i, c in enumerate(data.coms):
        for s_i, s in enumerate(("dom", "imp")):
            for u_i, u in enumerate(data.locusr):
                base = float(data.use[c_i, s_i, u_i])
                if base:
                    g = growth("P", (leaf(c, s),), "X", (leaf(c, s), u))
                    offer(base, use_new[c_i, s_i, u_i], g, f"USE({c},{s},{u})")
        base = float(data.use[c_i, 0, nu])
        if base:
            g = growth("P", (leaf(c, "dom"),), "XEXP", (c,))
            offer(base, use_new[c_i, 0, nu], g, f"USE({c},dom,Exp)")
    for f_i, f in enumerate(data.facs):
        for i_i, i in enumerate(data.inds):
            base = float(data.factor[f_i, i_i])
            if base:
                g = growth("PT", (f, i), "XT", (f, i))
                offer(base, fac_new[f_i, i_i], g, f"FACT({f},{i})")

"""``results()`` reports every % variable of GTAP v7, checked against recorded GEMSIM runs.

The oracle is GEMSIM's ``solution.sl4`` of Burfisher's runs (``data/gtap7/nus333``,
recorded with RunGTAP, Gragg): every % variable that moves there must be in
``results().tables`` or in ``gtap7_report.excluded()``, and each one within its bound.
Cells with no % change (a zero level before the shock: ``results().undefined``) are
left out. The bounds are the measured gaps (MAR-345), named where they exceed 0.05 pp.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from equilibria.babel.har.sl4 import read_sl4_changes
from equilibria.compare.gtap7_report import excluded
from equilibria.core.exercise import Exercise
from equilibria.gtap import results
from equilibria.gtap._load import load
from equilibria.gtap._replicate import SHOCK_STEPS
from equilibria.gtap._shock import shock
from equilibria.sources import dataset_dir
from equilibria.templates.gtap.cmf import read_cmf, run_dir
from equilibria.templates.gtap.recipe import gtap_static
from equilibria.templates.gtap.template import GTAP

DEFAULT_PP = 0.05
KNOWN_PP = {
    # government's Cobb-Douglas nest solved at sigma = 1.01 (gtap7_corong.yaml,
    # notes.unit_sigma): about 0.5 % of the change
    "qgd": 0.3, "qga": 0.3, "qgm": 0.3,
    # margin supply: the same cell replicate() lists (tests/gtap/test_door_replicate.py)
    "qst": 0.16,
    # Divisia indices along GEMPACK's path, integrated here on a log-linear path
    "pcgdswld": 0.1, "globalcgds": 0.1, "psw": 0.1,
}  # fmt: skip


def _sl4_pct(exp: str) -> dict[str, dict[tuple[str, ...], float]]:
    sl4 = read_sl4_changes(run_dir("nus333", exp) / "solution.sl4")
    out = {}
    for var, ch in sl4.changes.items():
        if ch.kind != "p":
            continue
        labels = [[str(e).strip() for e in els] for els in ch.set_elements]
        out[var.lower()] = {
            tuple(labels[d][i] for d, i in enumerate(idx)): float(ch.values[idx])
            for idx in itertools.product(*(range(len(lab)) for lab in labels))
        }
    return out


def _run(exp: str, backend: str):
    folder = dataset_dir("nus333")
    run = read_cmf(run_dir("nus333", exp), load(str(folder)))
    params = load(str(folder), prm=run.prm)
    ex = Exercise(
        GTAP(
            params,
            run.closure,
            residual_region=list(params.sets.r)[-1],
            backend=backend,
        ),
        gtap_static("gtap", solve_check=True, shock_steps=SHOCK_STEPS),
        shock=shock(run.shock, params, run.closure),
    )
    ex.run()
    return results(ex)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("exp", "backend"),
    [
        ("tbl46a", "family"),
        ("tbl65b", "family"),
        ("me3a", "family"),
        ("tbl46a", "pyomo"),
    ],
)
def test_every_gempack_variable(exp: str, backend: str) -> None:
    gem = _sl4_pct(exp)
    res = _run(exp, backend)
    skip = excluded()
    moving = {
        v for v, cells in gem.items() if any(abs(x) > 1e-9 for x in cells.values())
    }
    assert sorted(moving - set(res.tables) - set(skip)) == []
    over = {}
    for var, table in res.tables.items():
        if var not in gem:
            continue
        undefined = res.undefined.get(var, set())
        gaps = []
        for key, x in table["pct"].items():
            cell = (
                key
                if isinstance(key, tuple)
                else (() if table.index.name is None else (key,))
            )
            if cell in undefined or cell not in gem[var]:
                continue
            gaps.append(abs(float(x) - gem[var][cell]))
        if gaps and max(gaps) > KNOWN_PP.get(var, DEFAULT_PP):
            over[var] = round(max(gaps), 4)
    assert over == {}
    assert np.isfinite(res.ev).all()


def test_excluded_has_a_reason_for_each() -> None:
    skip = excluded()
    assert {"tm", "to", "tms", "c1_r", "tot2"} <= set(skip)
    assert all(why for why in skip.values())

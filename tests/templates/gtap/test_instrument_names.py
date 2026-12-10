"""The GEMPACK instrument map of GTAP v7 (``templates/gtap/gempack_instruments.yaml``).

Two independent sources check it: the shock lines of the GEMSIM runs of Burfisher's
exercises (``run.cmf``, GEMPACK names) and the same exercises written by hand in
equilibria names in ``scripts/gtap/run_burfisher.py``.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

from equilibria.templates.gtap.instrument_names import (
    gempack_instruments,
    to_equilibria,
)

ROOT = Path(__file__).resolve().parents[3]
GRAGG = ROOT / "data" / "gtap7" / "nus333" / "gemsim_burfisher_gragg"
NUS333_SETS = {
    "r": ("USA", "ROW"),
    "rp": ("USA", "ROW"),
    "i": ("AGR", "MFG", "SER"),
    "a": ("AGR", "MFG", "SER"),
    "f": ("LAND", "LABOR", "CAPITAL"),
    "m": ("SER",),  # nus333's one margin commodity
}
# A plain shock line: Shock name("a","b",...) = number;
PLAIN = re.compile(r'^\s*shock\s+(\w+)\(((?:"[^"]+",?)+)\)\s*=\s*(-?[\d.]+)\s*;', re.I)


def _run_burfisher():
    path = ROOT / "scripts" / "gtap" / "run_burfisher.py"
    spec = importlib.util.spec_from_file_location("run_burfisher_names", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tms_goes_to_imptx_exporter_commodity_importer() -> None:
    row = gempack_instruments()["tms"]
    assert row.equilibria == "imptx"
    assert row.dims == ("COMM", "REG", "REG")
    assert to_equilibria(row, ("MFG", "ROW", "USA"), NUS333_SETS) == [
        ("ROW", "MFG", "USA")
    ]


def test_agent_taxes_fix_the_agent() -> None:
    row = gempack_instruments()["tpdall"]
    assert to_equilibria(row, ("MFG", "USA"), NUS333_SETS) == [("USA", "MFG", "hhd")]
    row = gempack_instruments()["tgm"]
    assert to_equilibria(row, ("AGR", "ROW"), NUS333_SETS) == [("ROW", "AGR", "gov")]


def test_source_generic_tariff_spreads_over_exporters() -> None:
    row = gempack_instruments()["tm"]
    assert to_equilibria(row, ("MFG", "USA"), NUS333_SETS) == [
        ("USA", "MFG", "USA"),
        ("ROW", "MFG", "USA"),
    ]


def test_names_with_no_instrument_have_no_index() -> None:
    rows = gempack_instruments()
    assert rows["au"].index is None
    assert rows["pfactwld"].index is None  # the numeraire, not a ShockBlock instrument


def test_every_burfisher_shock_line_lands_on_run_burfishers_cell() -> None:
    """Every plain shock line of a GEMSIM ``run.cmf`` whose exercise
    ``run_burfisher.EXERCISES`` writes by hand: the map sends the GEMPACK cell to the
    cell (and %) written there."""
    from equilibria.gtap import load

    exercises = _run_burfisher().EXERCISES
    vtwr = load("nus333").benchmark.vtwr  # (exporter, commodity, importer, margin)
    rows = gempack_instruments()
    checked = set()
    for exp, (_prm, hand) in exercises.items():
        cmf = GRAGG / exp.lower() / "run.cmf"
        if not cmf.exists():
            continue
        for line in cmf.read_text().splitlines():
            m = PLAIN.match(line)
            if m is None:
                continue
            name, labels, pct = m.group(1).lower(), m.group(2), float(m.group(3))
            spelt = {x.lower(): x for xs in NUS333_SETS.values() for x in xs}
            key = tuple(spelt[x.lower()] for x in re.findall(r'"([^"]+)"', labels))
            if rows.get(name) is None or rows[name].index is None:
                continue  # a swapped or derived name (ME9's qgdp, aoreg): not a cell map
            written = {(v, tuple(c), p) for v, c, p in hand}
            reached = {
                (rows[name].equilibria, cell, pct)
                for cell in to_equilibria(rows[name], key, NUS333_SETS)
            }
            # a spreading name also reaches routes with no margin flow, which
            # run_burfisher leaves out and shock() drops (no live row reads them)
            extra = {c for _, c, _ in reached - written}
            assert all(vtwr.get((s, i, d, m), 0.0) == 0.0 for m, s, i, d in extra), (
                f"{exp}: {line.strip()} -> {sorted(extra)}"
            )
            assert reached & written, f"{exp}: {line.strip()}"
            checked.add(name)
    # the instruments the plain lines of the book reach
    assert {"tms", "to", "tpdall", "tfe", "aoall", "avaall", "ams", "qe"} <= checked


def test_altertax_closure_reads_the_moved_map() -> None:
    from equilibria.family.altertax.closure import load_closure_map

    path = (
        ROOT / "src" / "equilibria" / "templates" / "gtap" / "gempack_instruments.yaml"
    )
    assert load_closure_map() == yaml.safe_load(path.read_text())


@pytest.mark.parametrize("name", sorted(r for r in ("tms", "to", "tfd", "atall")))
def test_index_points_at_existing_dims(name: str) -> None:
    row = gempack_instruments()[name]
    assert row.index is not None
    ints = [x for x in row.index if isinstance(x, int)]
    assert sorted(ints) == list(range(len(row.dims)))

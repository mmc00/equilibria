"""The Corong (2017) <-> TABLO <-> GAMS <-> equilibria table (MAR-294) is complete and
names things that exist.

Independent oracles, read here and not from the table:
  - the TABLO side: every ``Equation`` declared in the recorded ``gtapv7.tab``
    (RunGTAP 3.75), parsed by this test;
  - the GAMS and equilibria sides: ``gtap7_names.yaml``, which
    tests/compare/test_gtap7_names.py checks against the recorded GAMS ``model.gms``
    and the built block model;
  - post-solve rows: the function they name must import.

What is required:
  1. One row per TABLO equation, in the order of the ``.tab``, and no other rows.
  2. No row is left to review (``todo``) and every status is a known one.
  3. Every row that is not ``levels`` says why.
  4. A GAMS/equilibria pair is a pair of gtap7_names.yaml: the table cannot pair
     an equation with a family the names map pairs with something else.
  5. Corong equation numbers exist in the paper (1-98).
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from functools import cache
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MAPS = ROOT / "src/equilibria/compare/maps"
TAB = ROOT / "data/gtap7/gempack_rungtap375/gtapv7.tab"

STATUSES = {
    "levels",
    "index",
    "inline",
    "instrument",
    "post_solve",
    "deviation",
    "absent",
}
CORONG_EQS = range(1, 99)  # Corong et al. (2017) number equations (1) to (98)


@cache
def _rows() -> list[dict]:
    return yaml.safe_load((MAPS / "gtap7_corong.yaml").read_text())["equations"]


@cache
def _tab_equations() -> list[str]:
    text = TAB.read_text(errors="replace")
    text = re.sub(r"![^!]*!", "", text)  # TABLO comments, which mention equation names
    names = re.findall(r"(?im)^\s*Equation\s+(E_\w+)", text)
    # Anti-vacuity: if the parser stops reading the .tab, do not pass green.
    assert len(names) > 200, len(names)
    return names


@cache
def _name_pairs() -> set[tuple[str, str]]:
    doc = yaml.safe_load((MAPS / "gtap7_names.yaml").read_text())
    pairs = set()
    for row in doc["equations"]:
        gams, eq = row.get("gams"), row.get("equilibria")
        if isinstance(gams, str) and isinstance(eq, str):
            pairs.add((gams.lower(), eq))
    assert len(pairs) > 80, len(pairs)
    return pairs


def _as_list(value) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def test_one_row_per_tablo_equation_in_order():
    assert [r["tablo"] for r in _rows()] == _tab_equations()


def test_every_row_is_reviewed():
    bad = {r["tablo"]: r["status"] for r in _rows() if r["status"] not in STATUSES}
    assert not bad, bad


def test_every_departure_from_levels_says_why():
    missing = [
        r["tablo"] for r in _rows() if r["status"] != "levels" and not r.get("why")
    ]
    assert not missing, missing


def test_pairs_are_pairs_of_the_names_map():
    pairs = _name_pairs()
    bad = []
    for r in _rows():
        if r["status"] == "post_solve":
            continue
        gams, eqs = _as_list(r.get("gams")), _as_list(r.get("equilibria"))
        if not gams or not eqs:
            continue
        # Every GAMS equation of the row is paired with one of its equilibria rows
        # (E_pe1 adds eq_xft, which the names map pairs with xfteq).
        for g in gams:
            if not any((g.lower(), e) in pairs for e in eqs):
                bad.append((r["tablo"], g, eqs))
    assert not bad, bad


@pytest.mark.parametrize(
    "row",
    [r for r in _rows() if r["status"] == "post_solve"],
    ids=lambda r: r["tablo"],
)
def test_post_solve_rows_name_a_function(row):
    module, _, func = row["equilibria"].rpartition(".")
    mod = importlib.import_module(f"equilibria.templates.gtap.{module}")
    assert callable(getattr(mod, func))


def test_corong_numbers_exist():
    bad = [
        (r["tablo"], n)
        for r in _rows()
        for n in _as_list_int(r.get("corong_eq"))
        if n not in CORONG_EQS
    ]
    assert not bad, bad


def _as_list_int(value) -> list[int]:
    if value is None:
        return []
    return [value] if isinstance(value, int) else list(value)


def test_table_a1_names_a_gams_equation():
    gams = {g for g, _ in _name_pairs()}
    bad = [
        (r["tablo"], r["table_a1"])
        for r in _rows()
        if "table_a1" in r and r["table_a1"] not in gams
    ]
    assert not bad, bad


def test_doc_in_sync():
    """The committed page must equal render(): regenerate and commit on drift."""
    spec = importlib.util.spec_from_file_location(
        "gen_corong_doc", ROOT / "scripts/gtap/gen_corong_doc.py"
    )
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    assert gen.DOC_PATH.read_text(encoding="utf-8") == gen.render(), (
        "docs/site/guide/gtap7_corong_correspondence.md is stale: run "
        "`uv run python scripts/gtap/gen_corong_doc.py` and commit."
    )

"""Los ejercicios de Burfisher: equilibria contra GEMPACK en niveles, pre y post, con
scripts/gtap/compare_burfisher_gempack.py. Oraculo: ejemplo 18 de
tests/compare/_oracle.py (el .sl4 leido a mano, sin equilibria.compare)."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import pytest

from tests.compare import _oracle as O

SCRIPT = O.ROOT / "scripts" / "gtap" / "compare_burfisher_gempack.py"
EXERCISES = sorted(O.EX18_EQ)


def _script() -> Any:
    spec = importlib.util.spec_from_file_location("compare_burfisher_gempack", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("exp", EXERCISES)
def test_equilibria_contra_gempack_en_un_ejercicio(exp: str) -> None:
    mod = _script()
    r = mod.run(exp, *mod.cg.load_eq_json(O.EX18_EQ[exp]), O.EX18_FIX)
    assert {k: s["cells"] for k, s in r.summary.items()} == O.EX18_CELLS
    o = r.overall
    assert o["cells"] == O.EX18_TOTAL
    for thr, n in O.EX18_WITHIN[exp].items():
        assert o["pct_within"][thr] == pytest.approx(100.0 * n / O.EX18_TOTAL)
    assert o["max"] == pytest.approx(O.EX18_MAX[exp], rel=1e-4)
    assert (o["max_variable"], o["max_cell"]) == O.EX18_MAX_CELL[exp]
    assert not r.unmatched


@pytest.mark.parametrize("exp", EXERCISES)
def test_el_metodo_sale_del_log_de_gempack(exp: str) -> None:
    assert _script().method(exp, O.EX18_FIX) == O.EX18_METHOD[exp]


def test_las_variables_sin_nivel_se_excluyen_con_motivo() -> None:
    mod = _script()
    r = mod.run("tbl46a", *mod.cg.load_eq_json(O.EX18_EQ["tbl46a"]), O.EX18_FIX)
    for var in O.EX18_NO_LEVEL:
        assert "sin nivel" in r.excluded[var], var
        assert var not in r.summary


def test_un_log_sin_metodo_es_un_error(tmp_path) -> None:
    (tmp_path / "run.cmf").write_text("Steps = 2 4 6;\n")
    with pytest.raises(ValueError, match="no dice el metodo"):
        _script().method("X", tmp_path)


def test_hay_solucion_gempack_para_los_37_ejercicios() -> None:
    mod = _script()
    con = {e for e in mod.rb.EXERCISES if mod.solution(e, O.EX18_FIX) is not None}
    assert set(mod.rb.EXERCISES) - con == {"TBL53"}
    johansen = {e for e in con if mod.method(e, O.EX18_FIX) == "Johansen"}
    assert johansen == {
        "TBL45A", "TBL45B", "TBL45C", "TBL64", "ME4A", "ME4B", "GTAPV7"
    }  # fmt: skip


def test_con_dos_lineas_method_vale_la_ultima(tmp_path) -> None:
    """GEMPACK toma la ultima ``Method`` del command file (tools/gempack-oracle)."""
    (tmp_path / "run.cmf").write_text(
        " Method = Gragg;\n Steps = 2 4 6;\n Method = Johansen;\n"
    )
    assert _script().method("X", tmp_path) == "Johansen"


def test_a_run_folder_compares_exactly_one_exercise(tmp_path) -> None:
    """A folder is one run: without --only naming one exercise, every exercise would
    be compared against that same run and the tables would look plausible."""
    mod = _script()
    assert mod.exercises("TBL46A", tmp_path) == ["TBL46A"]
    assert mod.exercises("", "gragg") == list(mod.rb.EXERCISES)
    for only in ("", "TBL46A,ME9C"):
        with pytest.raises(ValueError, match="one run"):
            mod.exercises(only, tmp_path)


GRAGG = "gragg"  # compare_burfisher_gempack's source: nus333/gemsim_burfisher_gragg/


def test_las_corridas_del_paso_5_son_todas_gragg() -> None:
    """Gragg 2-4-6: Gragg tambien donde el libro usa Johansen (TBL45A, TBL64...)."""
    mod = _script()
    con = {e for e in mod.rb.EXERCISES if mod.solution(e, GRAGG) is not None}
    # D1 (plan-phase-3b): ME4A and ME4B fail with Gragg ("Accuracy too low") and have
    # no Gragg run; their oracle is the book's Johansen run. TBL53 and GTAPV7 got
    # theirs in phase 3a-2.
    assert set(mod.rb.EXERCISES) - con == {"ME4A", "ME4B"}
    assert {mod.method(e, GRAGG) for e in con} == {"Gragg"}


def test_con_el_tab_de_niveles_las_6_variables_se_comparan() -> None:
    mod = _script()
    r = mod.run("tbl46a", *mod.cg.load_eq_json(O.EX18_EQ["tbl46a"]), GRAGG)
    for var in O.EX18_NO_LEVEL:
        assert var not in r.excluded, (var, r.excluded.get(var))
        assert r.summary[var]["cells"] > 0, var


def test_gempack_dir_elige_las_corridas(tmp_path, monkeypatch) -> None:
    import json

    mod = _script()
    out = tmp_path / "r.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--only", "TBL45A", "--eq-dir", str(O.EX18_EQ["tbl45a"].parent),
         "--gempack-dir", GRAGG, "--json", str(out)],
    )  # fmt: skip
    assert mod.main() == 0
    assert json.loads(out.read_text())["TBL45A"]["method"] == "Gragg"


def test_json_says_whether_equilibria_solved(tmp_path, monkeypatch) -> None:
    """``--json`` carries the solve codes and ``solved``: a report from a solve that
    did not reach the optimum is marked, not passed off as a result (MAR-264). From
    stored levels (``--eq-dir``) nothing was solved: ``solved`` is None."""
    import json

    mod = _script()
    stored = mod.cg.load_eq_json(O.EX18_EQ["tbl45a"])
    codes = {"check": "optimal", "shock": "infeasible"}
    monkeypatch.setattr(mod, "solve_with_codes", lambda exp, backend: (*stored, codes))
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["x", "--only", "TBL45A", "--json", str(out)])
    assert mod.main() == 0
    got = json.loads(out.read_text())["TBL45A"]
    assert got["solved"] is False and got["codes"] == codes

    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--only", "TBL45A", "--eq-dir", str(O.EX18_EQ["tbl45a"].parent),
         "--json", str(out)],
    )  # fmt: skip
    assert mod.main() == 0
    assert json.loads(out.read_text())["TBL45A"]["solved"] is None

"""The cases triage and probe read (MAR-210): the common driver, on both backends,
against the recorded GAMS runs."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "parity"))
sys.path.insert(0, str(ROOT / "scripts" / "gtap"))

from _adapter_protocol import (  # noqa: E402  # ty: ignore[import-not-found]
    AdapterRegistry,
)
from _triage_steps import (  # noqa: E402  # ty: ignore[import-not-found]
    compare,
    step_isolate,
    step_locate,
    step_residuals,
)

# Python follows GTAP v7's psave, not GAMS's (test_nus333_psave_gtap)
NOT_GAMS = {("nus333", "shock_tm10"): {"psave", "chiSave"}}


def _adapter(backend: str = "pyomo"):
    return AdapterRegistry.get("gtap")(backend)


def _gaps(backend: str, dataset: str, scenario: str):
    adapter = _adapter(backend)
    point = adapter.solved_point(dataset, scenario)
    gdx = adapter.reference_gdx(dataset, scenario)
    rows, _absent = compare(
        adapter.lookup(point),
        adapter.load_reference(gdx, dataset, scenario),
        skip=adapter.unsolved(dataset, scenario),
    )
    return point, rows


@pytest.mark.needs_path
@pytest.mark.needs_gdxdump
@pytest.mark.parametrize(
    ("dataset", "scenario"),
    [
        ("gtap7_3x3", "altertax_check"),
        ("gtap7_3x3", "altertax_shock"),
        ("gtap7_3x3", "gtap_shock"),
        ("nus333", "baseline"),
        ("nus333", "shock_tm10"),
    ],
)
def test_pyomo_case_is_the_gams_run(dataset, scenario):
    point, rows = _gaps("pyomo", dataset, scenario)
    assert point.code == "optimal"
    off = {r["gams_var"] for r in step_locate(rows, top_n=99)}
    assert off == NOT_GAMS.get((dataset, scenario), set())
    # enough was compared for that to mean something
    assert sum(r["match"] for r in rows) > 800
    assert step_residuals(point.rows(), tol_abs=1e-6) == []


@pytest.mark.needs_gdxdump
def test_family_case_is_the_gams_run():
    pytest.importorskip("jax")
    pytest.importorskip("mumps")
    point, rows = _gaps("family", "gtap7_3x3", "gtap_shock")
    assert step_locate(rows) == []
    assert sum(r["match"] for r in rows) > 800
    with pytest.raises(ValueError, match="no residual by row"):
        point.rows()


@pytest.mark.needs_path
def test_start_point_is_not_solved():
    point = _adapter().start_point("gtap7_3x3", "gtap_shock")
    assert point.code is None
    # the tariff moved, nothing else: its own rows are off
    assert point.rows()[0][0] > 1e-3


def test_cases_by_backend():
    pyomo = _adapter().enumerate_combinations()
    family = _adapter("family").enumerate_combinations()
    assert ("gtap7_3x3", "altertax_shock") in pyomo
    assert ("gtap7_3x3", "altertax_shock") not in family
    # past the 3 minutes a Pyomo run may take (ADR-0014)
    assert ("gtap7_20x41", "gtap_shock") not in pyomo
    with pytest.raises(ValueError, match="no case"):
        _adapter().period("gtap7_3x3", "nope")


def test_compare_counts_match_diverge_and_missing():
    python = {("a",): 1.0, ("b",): 2.0}
    rows, absent = compare(
        lambda name: (python.get, "x") if name == "x" else (None, None),
        {"x": {("a",): 1.0, ("b",): 1.0, ("c",): 1.0}, "y": {(): 1.0}, "cv": {(): 1.0}},
        skip={"cv"},
    )
    row = step_isolate(rows, "X")
    assert row is not None
    assert (row["match"], row["diverge"], row["missing"]) == (1, 1, 1)
    assert row["worst"] == {"key": ("b",), "py_val": 2.0, "gams_val": 1.0}
    assert absent == ["y"]


def test_residuals_keep_the_equations_at_the_cell():
    rows = [(3.0, "eq_a", ("USA", "Food")), (2.0, "eq_b", ("ROW", "Food"))]
    assert step_residuals(rows, cell=("Food", "ROW")) == [rows[1]]
    assert step_residuals(rows, tol_abs=2.5) == [rows[0]]


def _triage(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/parity/triage.py", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=170,
    )


@pytest.mark.needs_path
@pytest.mark.needs_gdxdump
def test_triage_cli_locates_and_isolates():
    case = ("--dataset", "nus333", "--scenario", "shock_tm10")
    out = _triage(*case)
    assert out.returncode == 0, out.stderr
    assert "psave" in out.stdout
    one = _triage(*case, "--inspect", "psave")
    assert one.returncode == 0, one.stderr
    assert "gams=" in one.stdout


def test_triage_cli_refuses_an_unknown_case():
    out = _triage("--dataset", "gtap7_3x3", "--scenario", "nope")
    assert out.returncode == 2
    assert "error" in out.stderr

"""Solve test: the NLP base model, seeded at the benchmark, stays at residual≈0.

The pep2 BASE benchmark reproduces the SAM, so a faithful model solved from the
benchmark point must return a small max residual (the cyipopt solver early-exits there).
A large residual means an equation differs from the reference — a real fidelity bug."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from equilibria._local_refs import path_capi_src
from equilibria.babel.gdx.reader import read_gdx, read_variable_values
from equilibria.sources import dataset_dir, reference

ROOT = Path(__file__).resolve().parents[3]
SAM = ROOT / "src/equilibria/templates/reference/pep2/data/SAM-V2_0.gdx"
VALPAR = ROOT / "src/equilibria/templates/reference/pep2/data/VAL_PAR.xlsx"
_HAS_IPOPT = importlib.util.find_spec("pyomo") is not None


@pytest.fixture(scope="module")
def state():
    from equilibria.templates.pep_calibration_unified import PEPModelCalibrator

    return PEPModelCalibrator(sam_file=SAM, val_par_file=VALPAR).calibrate()


@pytest.mark.skipif(not SAM.exists(), reason="pep2 SAM not present")
def test_base_benchmark_residual_small(state):
    from pyomo.environ import SolverFactory

    if not SolverFactory("ipopt").available():
        pytest.skip("ipopt not available")
    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
    from equilibria.templates.pep_pyomo.pep_pyomo_solver import _max_residual, solve_pep

    m = build_pep_model(state, variant="base", form="nlp")
    # residual AT the seed (before solving) — the benchmark should nearly satisfy the system
    seed_resid = _max_residual(m)
    res = solve_pep(m)
    # after solving it must be feasible; report both for diagnosis
    assert res.code == 1, (
        f"did not converge: {res.message} (resid {res.max_residual:.2e})"
    )
    assert res.max_residual < 1e-3, (
        f"max residual {res.max_residual:.2e} too large (seed was {seed_resid:.2e}) — "
        f"an equation likely differs from the reference"
    )


@pytest.mark.skipif(not SAM.exists(), reason="pep2 SAM not present")
def test_faithful_at_benchmark(state):
    """95 of 96 equation families hold at the exact benchmark seed. The ONE exception is
    eq92 (GDP_IB accounting identity), whose residual equals the calibration's own
    documented imbalance (GDP_MPO − GDP_IBO ≈ 2026, state.validation.passed=False) —
    a reference DATA hole, not a port bug. This is the structural-fidelity gate."""
    from pyomo.environ import Constraint, value

    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model

    m = build_pep_model(state, variant="base", form="nlp")
    violated = []
    for c in m.component_objects(Constraint, active=True):
        for idx in c:
            con = c[idx]
            body = value(con.body, exception=False)
            tgt = (
                value(con.lower, exception=False)
                if con.lower is not None
                else value(con.upper, exception=False)
            )
            if body is None or tgt is None:
                continue
            if abs(body - tgt) > 1.0:  # 1.0 unit tolerance on ~1e4-scale levels
                violated.append(c.name)
                break
    # only eq92 (the calibration's 2026 GDP_IB imbalance) may violate
    assert set(violated) <= {"eq92"}, (
        f"unexpected benchmark violations: {sorted(set(violated))}"
    )


@pytest.mark.skipif(not SAM.exists(), reason="pep2 SAM not present")
def test_no_ces_overflow_at_benchmark(state):
    """Every constraint body must be FINITE at the benchmark seed. The MCP square-closure
    fixes structural-zero labor cells (LD=0); eq5's composite-labor CES must skip them
    (`if (l,j) in LDact`) or `0**(-rho)` overflows — the bug that made PATH 'diverge' to a
    constant 7.74e15 (a deterministic eval overflow, not a solver basin). Guards eq5/eq7."""
    import math

    from pyomo.environ import Constraint, value

    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model

    m = build_pep_model(state, variant="base", form="mcp")
    bad = []
    for c in m.component_data_objects(Constraint, active=True):
        b = value(c.body, exception=False)
        if b is None or math.isinf(b) or math.isnan(b) or abs(b) > 1e10:
            bad.append(c.name)
    assert not bad, f"constraint bodies overflow at benchmark (CES 0**-rho?): {bad[:6]}"


@pytest.mark.skipif(not SAM.exists(), reason="pep2 SAM not present")
def test_nlp_mcp_mirror(state):
    """NLP and MCP forms, solved from the same feasible benchmark seed, land on the SAME
    point (the parity anchor) — 466/466 economic cells match exactly. Structural-zero prices
    (e.g. PD['othind'], no domestic demand) are filled from their *O benchmark in BOTH forms,
    matching GAMS (whose native MCP leaves them free at PDO=1.132). LEON (the Walras slack)
    is form-defining and excluded. Requires PATH for the MCP solve; skips cleanly otherwise."""
    import sys

    src = str(path_capi_src())
    if Path(src).exists() and src not in sys.path:
        sys.path.insert(0, src)
    if importlib.util.find_spec("path_capi_python") is None:
        pytest.skip("path_capi_python unavailable for MCP mirror")
    from pyomo.environ import Var, value

    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
    from equilibria.templates.pep_pyomo.pep_pyomo_solver import (
        _ensure_path_lib,
        solve_pep,
    )

    _ensure_path_lib()

    def vals(m):
        d = {}
        for v in m.component_objects(Var, active=True):
            for idx in v:
                x = value(v[idx], exception=False)
                if x is not None:
                    d[(v.name, idx)] = float(x)
        return d

    mn = build_pep_model(state, variant="base", form="nlp")
    rn = solve_pep(mn)
    vn = vals(mn)
    mm = build_pep_model(state, variant="base", form="mcp")
    rm = solve_pep(mm)
    vm = vals(mm)
    assert rn.code == 1 and rm.code == 1, f"NLP={rn.message} MCP={rm.message}"
    keys = [k for k in (set(vn) & set(vm)) if k[0] != "LEON"]

    def match(a, b):
        return abs(a - b) <= 1e-4 + 1e-4 * max(abs(a), abs(b))

    diffs = sorted(
        (k for k in keys if not match(vn[k], vm[k])), key=lambda k: -abs(vn[k] - vm[k])
    )
    # NLP and MCP are an exact mirror — no cell differs
    assert diffs == [], (
        f"unexpected NLP↔MCP mirror diffs: {[(k, vn[k], vm[k]) for k in diffs[:5]]}"
    )


CELLS = 400  # the GAMS variable cells the Pyomo model has, less LEON (the Walras slack)


def _gams_cells(experiment):
    """Every variable cell of a recorded GAMS-native MCP result: {(name, index): record}."""
    folder = reference("pep2", "gams", form="mcp", experiment=experiment)
    data = read_gdx(folder / "results.gdx")
    return {
        (s["name"], index): record
        for s in data["symbols"]
        if s["type_name"] == "variable"
        for index, record in read_variable_values(data, s["name"]).items()
    }


@pytest.fixture
def path_capi(monkeypatch):
    """path_capi_python from its checkout, where the environment has not installed it."""
    monkeypatch.syspath_prepend(str(path_capi_src()))


def _solve_mcp(state):
    """The MCP form solved with PATH, as {(name, index): value}."""
    from pyomo.environ import Var, value

    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
    from equilibria.templates.pep_pyomo.pep_pyomo_solver import solve_pep

    m = build_pep_model(state, variant="base", form="mcp")
    r = solve_pep(m)
    assert r.code == 1, f"MCP solve did not converge: {r.message}"
    return {
        (v.name, i if isinstance(i, tuple) else () if i is None else (i,)): float(x)
        for v in m.component_objects(Var, active=True)
        for i in v
        if (x := value(v[i], exception=False)) is not None
    }


def _assert_matches_gams(ours, gams):
    """Every GAMS cell has its Pyomo cell, and the two agree to 1e-6 relative (the
    largest difference measured is 1.6e-9; of the zeros, 1e-6, in VSTK). The only cells the Pyomo model may lack are
    the ones GAMS fixes (world prices, tax rates): there they are data, not unknowns."""
    missing = [k for k, r in gams.items() if k not in ours and r["lower"] != r["upper"]]
    assert not missing, f"free in GAMS, not in the Pyomo model: {missing[:5]}"
    cells = [k for k in gams if k in ours and k[0] != "LEON"]
    assert len(cells) == CELLS
    bad = {
        k: (ours[k], gams[k]["level"])
        for k in cells
        if ours[k] != pytest.approx(gams[k]["level"], rel=1e-6, abs=2e-6)
    }
    assert not bad, f"{len(bad)}/{len(cells)} differ: {list(bad.items())[:5]}"


@pytest.mark.needs_path
def test_mcp_matches_gams_native_mcp(state, path_capi):
    """The base case against the GAMS-native MCP (``MODEL /ALL/`` + ``SOLVE USING
    MCP``): same formulation, same PATH, so what is left is model fidelity."""
    _assert_matches_gams(_solve_mcp(state), _gams_cells("base"))


@pytest.mark.needs_path
def test_mcp_sim1_shock_matches_gams(path_capi):
    """The 25 % cut of the export tax (``ttix.fx = ttixO*0.75``) against the same shock
    in GAMS, in levels and in the change from the base, so the shock really moves the
    model. Calibrates afresh: the shock mutates ``ttixO`` in place."""
    from equilibria.templates.pep_calibration_unified import PEPModelCalibrator
    from equilibria.templates.pep_pyomo.pep_pyomo_scenarios import (
        apply_sim1_export_tax_cut,
    )

    def calibrated():
        return PEPModelCalibrator(sam_file=SAM, val_par_file=VALPAR).calibrate()

    shocked = calibrated()
    apply_sim1_export_tax_cut(shocked)
    ours, gams = _solve_mcp(shocked), _gams_cells("export_tax_cut25")
    _assert_matches_gams(ours, gams)

    ours0, gams0 = _solve_mcp(calibrated()), _gams_cells("base")
    change = {
        k: 100 * (gams[k]["level"] / gams0[k]["level"] - 1)
        for k in gams
        if k in ours and k[0] != "LEON" and abs(gams0[k]["level"]) > 1e-6
    }
    assert sum(abs(x) > 0.01 for x in change.values()) > 200
    for k, x in change.items():
        assert 100 * (ours[k] / ours0[k] - 1) == pytest.approx(x, abs=1e-6), k


@pytest.mark.needs_path
@pytest.mark.parametrize("seed", range(1, 9))
def test_mcp_does_not_depend_on_rounding(path_capi, seed):
    """A start moved by 1e-14 gives the same solution. When the equations and variables
    were paired in list order, PATH called it solved with one equation of intermediate
    demand open by up to 0.1 in 13 of 30 such starts, and on the CI machine with none."""
    import random

    from pyomo.environ import Var

    from equilibria.templates.pep_calibration_unified import PEPModelCalibrator
    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
    from equilibria.templates.pep_pyomo.pep_pyomo_scenarios import (
        apply_sim1_export_tax_cut,
    )
    from equilibria.templates.pep_pyomo.pep_pyomo_solver import solve_pep

    shocked = PEPModelCalibrator(sam_file=SAM, val_par_file=VALPAR).calibrate()
    apply_sim1_export_tax_cut(shocked)
    m = build_pep_model(shocked, variant="base", form="mcp")
    rng = random.Random(seed)
    for v in m.component_data_objects(Var, active=True):
        if not v.fixed and v.value:
            v.set_value(v.value * (1 + rng.uniform(-1, 1) * 1e-14))
    r = solve_pep(m)
    assert r.code == 1, r.message
    assert r.max_residual < 1e-5


def test_recorded_gams_ran_on_the_calibrated_data():
    """GAMS read the same SAM and parameters as the files the Pyomo model calibrates."""
    for name in ("SAM-V2_0.gdx", "VAL_PAR.gdx"):
        recorded = dataset_dir("pep2") / name
        assert recorded.read_bytes() == (SAM.parent / name).read_bytes(), name


@pytest.mark.skipif(not SAM.exists(), reason="pep2 SAM not present")
def test_objdef_variant_equals_base_nlp(state):
    """The objdef variant adds a DUMMY objective (`OBJDEF: OBJ==0`, min OBJ) — the
    `SOLVE NLP MINIMIZING OBJ` lineage. A constant objective can't change the equilibrium, so
    objdef-NLP must land on the exact same point as base-NLP (467/467 cells)."""
    from pyomo.environ import Var, value

    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
    from equilibria.templates.pep_pyomo.pep_pyomo_solver import solve_pep

    def vals(m):
        d = {}
        for v in m.component_objects(Var, active=True):
            if v.name == "OBJ":
                continue
            for i in v:
                x = value(v[i], exception=False)
                if x is not None:
                    d[(v.name, i)] = float(x)
        return d

    mb = build_pep_model(state, variant="base", form="nlp")
    rb = solve_pep(mb)
    mo = build_pep_model(state, variant="objdef", form="nlp")
    ro = solve_pep(mo)
    assert rb.code == 1 and ro.code == 1, f"base={rb.message} objdef={ro.message}"
    assert mo.find_component("OBJDEF") is not None, (
        "objdef-NLP must carry the OBJDEF constraint"
    )
    vb, vo = vals(mb), vals(mo)
    keys = set(vb) & set(vo)

    def match(a, b):
        return abs(a - b) <= 1e-4 + 1e-4 * max(abs(a), abs(b))

    bad = [k for k in keys if not match(vb[k], vo[k])]
    assert not bad, f"objdef-NLP diverged from base at {bad[:5]}"


@pytest.mark.skipif(not SAM.exists(), reason="pep2 SAM not present")
def test_objdef_mcp_is_square_and_solves(state):
    """objdef + MCP must stay SQUARE: OBJ is an NLP-only construct (its OBJDEF equation is
    added only on the NLP path), so it must NOT be declared for the MCP form — else it's an
    unpaired free var (359 vars vs 358 eqs) and PATH errors 'Got 358 expressions for 359
    variables'. Guards against that regression. Skips cleanly without PATH."""
    import sys

    src = str(path_capi_src())
    if Path(src).exists() and src not in sys.path:
        sys.path.insert(0, src)
    if importlib.util.find_spec("path_capi_python") is None:
        pytest.skip("path_capi_python unavailable for MCP solve")
    from pyomo.environ import Constraint, Var

    from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
    from equilibria.templates.pep_pyomo.pep_pyomo_solver import (
        _ensure_path_lib,
        solve_pep,
    )

    _ensure_path_lib()
    m = build_pep_model(state, variant="objdef", form="mcp")
    assert m.find_component("OBJ") is None, (
        "OBJ must not exist in the MCP form (unpaired free var)"
    )
    nfree = sum(1 for v in m.component_data_objects(Var, active=True) if not v.fixed)
    ncon = sum(1 for _ in m.component_data_objects(Constraint, active=True))
    assert nfree == ncon, f"objdef+mcp not square: {nfree} free vars vs {ncon} eqs"
    r = solve_pep(m)
    assert r.code == 1, f"objdef+mcp did not solve: {r.message}"

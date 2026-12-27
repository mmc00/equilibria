"""Solve the PEP Pyomo model and read variable values out.

NLP form: IPOPT on the raw model with ``nlp_scaling_method=none`` (faithful to GAMS,
which solves the raw model; the GTAP saga proved Pyomo's default gradient pre-scaling
steers IPOPT to a wrong basin — see project_gtap7_altertax_ref_and_nlp_scaling).

MCP form: PATH via path-capi-python (walras⊥LEON free-row, e fixed numeraire), mirroring
the GTAP MCP path. Falls back to a clear error if PATH is unavailable.

The benchmark BASE reproduces the SAM, so seeding at ``*O`` levels and solving should return
residual≈0 (the cyipopt solver early-exits there) — that is the parity anchor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pyomo.environ import Constraint, SolverFactory, Var, value

from equilibria.solver._closure_patches import structural_matching
from equilibria.solver.capped import capped_solve


def _ensure_path_lib() -> None:
    """Point PATH_CAPI_LIBPATH at the PATH C-API dylib (like GTAP's run_gtap), so the
    MCP solve is self-contained. Searches the known locations; no-op if already set."""
    import os
    from pathlib import Path

    if os.environ.get("PATH_CAPI_LIBPATH"):
        return
    from equilibria._local_refs import path_capi_lib, path_capi_lusol
    from equilibria.babel.gdx.gdxdump import locate_gdxdump

    # path_capi_lib() resolves by platform (.dylib on macOS, .so on Linux); before,
    # only the macOS ARM name was looked up, and on Linux nothing was found even
    # though the library was in the same folder.
    candidatos = [
        path_capi_lib(),
        Path.cwd() / ".cache" / "path_capi" / "libpath50.silicon.dylib",
    ]
    # The libpath that GAMS itself ships, in whatever installation there is: it was
    # a fixed path to v53 on macOS, so on Linux or with another version nothing
    # was found. `locate_gdxdump` gives the directory; the names vary by platform
    # and version, so they are tried by pattern.
    if (_gd := locate_gdxdump()) is not None:
        candidatos += sorted(Path(_gd).parent.glob("libpath*"), reverse=True)
    for cand in candidatos:
        if cand.exists():
            os.environ["PATH_CAPI_LIBPATH"] = str(cand)
            lusol = path_capi_lusol()
            if lusol.exists() and not os.environ.get("PATH_CAPI_LIBLUSOL"):
                os.environ["PATH_CAPI_LIBLUSOL"] = str(lusol)
            return


def _ensure_path_module() -> None:
    """Make `import path_capi_python` work even when the package isn't pip-installed in the
    active interpreter (e.g. a fresh `uv run` subprocess launched by the parity skill).
    Set EQUILIBRIA_PATH_CAPI_SRC to the path-capi-python checkout's src dir to opt in —
    no-op if the module already imports or the variable is unset."""
    import importlib.util
    import os
    import sys
    from pathlib import Path

    if importlib.util.find_spec("path_capi_python") is not None:
        return
    src = os.environ.get("EQUILIBRIA_PATH_CAPI_SRC")
    if src and (Path(src) / "path_capi_python").exists() and src not in sys.path:
        sys.path.insert(0, src)


@dataclass
class PEPSolveResult:
    code: int  # 1 = optimal/feasible, 2 = not converged
    max_residual: float
    values: dict[str, Any] = field(default_factory=dict)  # {var_name: {idx: value}}
    message: str = ""


def _collect_values(m) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for v in m.component_objects(Var, active=True):
        d = {}
        for idx in v:
            try:
                val = value(v[idx], exception=False)
            except Exception:
                val = None
            if val is not None:
                d[idx] = float(val)
        out[v.name] = d
    return out


def _max_residual(m) -> float:
    worst = 0.0
    for c in m.component_objects(Constraint, active=True):
        for idx in c:
            con = c[idx]
            try:
                body = value(con.body, exception=False)
                lo = (
                    value(con.lower, exception=False) if con.lower is not None else None
                )
                up = (
                    value(con.upper, exception=False) if con.upper is not None else None
                )
            except Exception:
                continue
            if body is None:
                continue
            target = lo if lo is not None else up
            if target is not None:
                worst = max(worst, abs(body - target))
    return worst


def solve_pep(m, tol: float = 1e-7, max_iter: int = 3000) -> PEPSolveResult:
    """Solve the built PEP model. NLP forms go through IPOPT (raw, no pre-scaling)."""
    form = m._pep.get("form", "nlp")
    if form == "mcp":
        return _solve_mcp(m, tol)
    # Early-exit: if the seed already satisfies the system (the benchmark BASE point IS
    # the calibration answer), do NOT re-solve — return it. Mirrors the original PEP
    # cyipopt solver (skips IPOPT when the guess is feasible, pep_model_solver_ipopt:2601)
    # and GAMS CNS (which confirms the loaded calibration, not re-optimizes). Otherwise a
    # constant-0 objective gives IPOPT no reason to stay and it drifts to another feasible
    # point (the homogeneous CGE has a manifold of them).
    seed_resid = _max_residual(m)
    if seed_resid <= max(tol * 100, 1e-4):
        return PEPSolveResult(
            code=1,
            max_residual=seed_resid,
            values=_collect_values(m),
            message="feasible-at-seed (no re-solve)",
        )
    opt = SolverFactory("ipopt")
    opt.options["nlp_scaling_method"] = "none"  # faithful to GAMS raw solve
    opt.options["tol"] = tol
    opt.options["max_iter"] = max_iter
    opt.options["print_level"] = 0
    res = capped_solve(opt, m, what="PEP IPOPT", tee=False, load_solutions=True)
    tc = str(res.solver.termination_condition)
    resid = _max_residual(m)
    ok = tc in ("optimal", "locallyOptimal", "feasible") or resid <= max(
        tol * 100, 1e-4
    )
    return PEPSolveResult(
        code=1 if ok else 2, max_residual=resid, values=_collect_values(m), message=tc
    )


def _solve_mcp(m, tol: float) -> PEPSolveResult:
    """MCP via PATH — the square PEP system (equality constraints, e fixed numeraire,
    WALRAS⊥LEON free-row) solved through path-capi's PATHCAPIBridgeSolver, which pairs
    equations↔variables and calls PATH. Requires path-capi-python; clear error if absent."""
    import importlib.util

    _ensure_path_module()  # inject path-capi-python's src onto sys.path if not importable
    if importlib.util.find_spec("path_capi_python") is None:
        return PEPSolveResult(
            code=2,
            max_residual=float("nan"),
            message="path_capi_python unavailable for MCP solve",
        )
    _ensure_path_lib()
    import path_capi_python  # noqa: F401  (registers the 'path_capi_bridge' SolverFactory)

    # NO early-exit for the MCP. The benchmark BASE point (GDP_BP=46707) is the CALIBRATION
    # seed, NOT a model solution — GAMS's own MCP solve MOVES off it to GDP_BP=46748.2084
    # (== valGDP_BP['SIM1'], where it closes the calibration's 2026 GDP_IB hole so
    # GDP_MP==GDP_IB and LEON->0). Exiting at the seed would report the un-solved benchmark
    # and DIVERGE from GAMS by ~0.1% on every quantity. Faithful behavior: run PATH and let
    # it find the true fixed point, exactly as GAMS does. (The NLP early-exit is separate;
    # its GAMS reference is the CNS-confirmed BASE — a different provenance.)
    opt = SolverFactory("path_capi_bridge")
    if not opt.available(exception_flag=False):
        return PEPSolveResult(
            code=2,
            max_residual=float("nan"),
            message="path_capi_bridge solver unavailable",
        )
    # The bridge pairs equation i with variable i, by position, and PATH accepts any
    # residual of the right sign in an equation whose variable sits at its bound. In list
    # order, eq9[othind,ser] got DI[adm,ind], which is zero: PATH could report "optimal"
    # with that equation open by 0.04. So each equation gets a variable of its own, and the
    # intermediate demands, the only ones that can be zero, get the one they define.
    free_vars = [v for v in m.component_data_objects(Var, active=True) if not v.fixed]
    rows = list(m.component_data_objects(Constraint, active=True))
    paired = structural_matching(
        rows, free_vars, forced_pairs=[(m.eq9[k].name, m.DI[k].name) for k in m.eq9]
    )
    try:
        # PyomoTimeCapExceeded (ADR-0014) is a BaseException: not caught below.
        res = capped_solve(
            opt,
            m,
            what="PEP PATH",
            load_solutions=True,
            constraints=rows,
            variables=paired,
        )
        tc = str(res.solver.termination_condition)
    except Exception as e:  # noqa: BLE001
        return PEPSolveResult(
            code=2, max_residual=float("nan"), message=f"PATH solve error: {e}"
        )
    resid = _max_residual(m)
    # PATH's word is not enough (see the pairing above): every equation has to close.
    ok = resid <= max(tol * 100, 1e-4)
    return PEPSolveResult(
        code=1 if ok else 2,
        max_residual=resid,
        values=_collect_values(m),
        message=f"PATH {tc}",
    )

"""Debugging tools that run right before the driver solves a period.

All of them are turned on with an environment variable that carries the period in
UPPERCASE (``P`` = BASE / CHECK / SHOCK) and are a no-op if it is not set:

  EQUILIBRIA_DEBUG_PROBE_PF_<P>=r,f       print the pf/pft/xf/xft seed of
                                          (r,f) and the residuals of its equations
  EQUILIBRIA_DEBUG_EXPORT_NL_<P>=path     write the prepared model to .nl and stop
  EQUILIBRIA_DEBUG_EXPORT_GMS_<P>=path    write the prepared model to .gms (as
                                          NLP maximize walras) and stop
  EQUILIBRIA_DEBUG_EXPORT_NL_<P>_NLP=path .nl reformulated as NLP maximize walras
                                          (the GAMS ifMCP=0 branch) and stop
  EQUILIBRIA_DEBUG_SOLVE_NLP_<P>_REPORT=path  solve that NLP with IPOPT in process
                                          and write the worst residuals to JSON

The exports raise RuntimeError on purpose: they stop the run right before the
solve.  The names for check are the usual ones
(EQUILIBRIA_DEBUG_EXPORT_NL_CHECK, ...).

The driver calls ``debug_before_solve`` before solving each period; in the shock,
after applying the tariff or the instrument (it sees what PATH solves).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path


def _in_period(idx, period: str) -> bool:
    if isinstance(idx, tuple):
        return bool(idx) and idx[-1] == period
    return idx == period


def _walras_as_objective(m, period: str, attr: str):
    """Reformulate the period as NLP maximize walras (GAMS ifMCP=0): turn off
    eq_walras[period] and expose walras[period], free, as the objective."""
    from pyomo.environ import Objective, maximize

    eq_walras = getattr(m, "eq_walras", None)
    if eq_walras is not None:
        for idx in list(eq_walras):
            if _in_period(idx, period) and eq_walras[idx].active:
                eq_walras[idx].deactivate()
    walras = getattr(m, "walras", None)
    if walras is None:
        raise RuntimeError(f"{attr}: model has no `walras` Var")
    try:
        wvd = walras[period]
    except Exception:
        wvd = walras
    # steps.mute_welfare (gtap) FIXES walras=0; as the objective it must be free, or
    # the objective is a constant with no gradient.
    if wvd.fixed:
        wvd.unfix()
    setattr(m, attr, Objective(expr=wvd, sense=maximize))
    return wvd


def _row_residuals(m, period: str, keep=lambda name, idx: True):
    from pyomo.environ import Constraint, value

    rows = []
    for c in m.component_objects(Constraint, active=True):
        for idx in c:
            cd = c[idx]
            if not cd.active or not _in_period(idx, period) or not keep(c.name, idx):
                continue
            try:
                b = value(cd.body)
                lo = value(cd.lower) if cd.lower is not None else None
                up = value(cd.upper) if cd.upper is not None else None
                r = 0.0
                if lo is not None:
                    r = max(r, abs(b - lo))
                if up is not None:
                    r = max(r, abs(b - up))
                rows.append((r, c.name, str(idx)))
            except Exception:
                pass
    rows.sort(reverse=True)
    return rows


def _probe_pf(m, period: str, spec: str) -> None:
    from pyomo.environ import value

    rr, ff = spec.split(",")[0], spec.split(",")[1]
    err = sys.stderr
    print(f"[probe-pf] --- {rr},{ff} {period} seed state ---", file=err)
    for idx in getattr(m, "pf", []):
        if idx[0] == rr and idx[1] == ff and idx[-1] == period:
            vd = m.pf[idx]
            print(f"[probe-pf]   pf{idx} = {value(vd):.6f}  fixed={vd.fixed}", file=err)
    for nm in ("pft", "xf", "xft"):
        comp = getattr(m, nm, None)
        if comp is None:
            continue
        for idx in comp:
            if (
                idx[0] == rr
                and rr
                and len(idx) >= 2
                and idx[1] == ff
                and idx[-1] == period
            ):
                with contextlib.suppress(Exception):
                    print(
                        f"[probe-pf]   {nm}{idx} = {value(comp[idx]):.6f}  "
                        f"fixed={comp[idx].fixed}",
                        file=err,
                    )

    def _touches_factor(name, idx):
        nml = name.lower()
        si = str(idx)
        return (
            any(k in nml for k in ("pf", "xf", "fnm", "endw", "fact"))
            and rr in si
            and ff in si
        )

    for res, n, i in _row_residuals(m, period, _touches_factor)[:12]:
        print(f"[probe-pf]   resid {res:.6e}  {n}{i}", file=err)
    for eqn in ("eq_pfteq", "eq_xfteq", "eq_fnm", "eq_pfeq"):
        eqc = getattr(m, eqn, None)
        if eqc is None:
            continue
        for idx in eqc:
            if rr in str(idx) and ff in str(idx) and period in str(idx):
                print(f"[probe-pf]   {eqn}{idx} active={eqc[idx].active}", file=err)


def _solve_nlp_report(m, period: str, path: str, var: str) -> None:
    from pyomo.environ import SolverFactory, value

    from equilibria.solver.capped import capped_solve

    wvd = _walras_as_objective(m, period, "_nlp_walras_objective")
    opt = SolverFactory("ipopt")
    opt.options["max_iter"] = 1000
    # Gradient-based scaling for near-zero SAM cells (xd~1e-6 with sigma 3.87):
    # unit scaling treats a 1e-6 row like an O(1) one.
    opt.options["nlp_scaling_method"] = "gradient-based"
    opt.options["bound_relax_factor"] = 0
    opt.options["mu_strategy"] = "adaptive"
    opt.options["tol"] = 1e-7
    # EQUILIBRIA_IPOPT_OPTS='{"mu_strategy":"monotone",...}' for A/B of options.
    override = os.environ.get("EQUILIBRIA_IPOPT_OPTS")
    if override:
        for k, v in json.loads(override).items():
            opt.options[k] = v
    res = capped_solve(opt, m, what="period_debug IPOPT", tee=True)
    report = {
        "solver_status": str(res.solver.status),
        "termination_condition": str(res.solver.termination_condition),
        "walras_value": value(wvd),
        "top_residuals": [
            {"resid": r, "eq": n, "idx": i}
            for r, n, i in _row_residuals(m, period)[:40]
        ],
    }
    Path(path).write_text(json.dumps(report, indent=2))
    print(f"[report] wrote {path}", file=sys.stderr)
    raise RuntimeError(f"{var}: stopping after in-process NLP solve+report")


def debug_before_solve(m, period: str) -> None:
    """Run the tools requested by environment variable for ``period``."""
    P = period.upper()
    env = os.environ.get

    spec = env(f"EQUILIBRIA_DEBUG_PROBE_PF_{P}")
    if spec:
        _probe_pf(m, period, spec)

    var = f"EQUILIBRIA_DEBUG_EXPORT_NL_{P}"
    path = env(var)
    if path:
        m.write(path, format="nl", io_options={"symbolic_solver_labels": True})
        print(f"[export] wrote {period}-period .nl to {path}", file=sys.stderr)
        raise RuntimeError(f"{var}: stopping right before PATH solves {period}")

    var = f"EQUILIBRIA_DEBUG_EXPORT_GMS_{P}"
    path = env(var)
    if path:
        # The GAMS writer needs an objective; the CNS/MCP has none.
        _walras_as_objective(m, period, "_nlp_walras_objective_gms")
        m.write(path, format="gams", io_options={"symbolic_solver_labels": True})
        print(f"[export] wrote {period}-period .gms to {path}", file=sys.stderr)
        raise RuntimeError(f"{var}: stopping right before PATH solves {period}")

    var = f"EQUILIBRIA_DEBUG_EXPORT_NL_{P}_NLP"
    path = env(var)
    if path:
        _walras_as_objective(m, period, "_nlp_walras_objective")
        m.write(path, format="nl", io_options={"symbolic_solver_labels": True})
        print(
            f"[export] wrote {period}-period NLP(maximize walras) .nl to {path}",
            file=sys.stderr,
        )
        raise RuntimeError(f"{var}: stopping right before PATH solves {period}")

    var = f"EQUILIBRIA_DEBUG_SOLVE_NLP_{P}_REPORT"
    path = env(var)
    if path:
        _solve_nlp_report(m, period, path, var)

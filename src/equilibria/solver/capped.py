"""A Pyomo ``SolverFactory`` solve under the Pyomo time cap (ADR-0014).

:func:`capped_solve` is the one way a Pyomo solver is called in equilibria. It
opens the run's clock when none is open (a solve outside an exercise counts on
its own), refuses to start past the cap, hands the solver the time left
(IPOPT ``max_wall_time``, PATH ``time_limit``) and, for a solver that runs as an
executable, Pyomo's ``timelimit`` too, which kills the process a moment after
it. A solve that stopped on that limit, or ended past the cap, raises
:class:`~equilibria.core.time_cap.PyomoTimeCapExceeded`.
"""

from __future__ import annotations

import subprocess
from typing import Any

from equilibria.core import time_cap

# Seconds the executable gets past its own time limit before Pyomo kills it (it
# needs them to write its .sol); Pyomo adds max(1 s, 1 %) on top.
KILL_GRACE = 15.0

# The option that bounds the wall time of each solver, in seconds.
TIME_OPTIONS = {"ipopt": "max_wall_time", "path": "time_limit"}


def solver_name(opt: Any) -> str:
    """The solver's name as ``SolverFactory`` knew it (``"ipopt"``, ``"path"``)."""
    name = getattr(opt, "name", None) or type(opt).__name__
    return str(name).lower()


# IPOPT reads max_wall_time from 3.14 on; an older one (3.13.2 on the CI
# runners) rejects the unknown keyword and does not solve at all, so it gets
# max_cpu_time instead (at least the wall time of a single-threaded solve).
IPOPT_WALL_TIME_SINCE = (3, 14)


def _option_for(opt: Any) -> str | None:
    name = solver_name(opt)
    option = TIME_OPTIONS.get(name)
    if name == "ipopt" and option is not None:
        try:
            version = tuple(opt.version() or ())
        except Exception:  # no executable or no version: keep the default
            version = ()
        if version and version[:2] < IPOPT_WALL_TIME_SINCE:
            return "max_cpu_time"
    return option


def limit_options(opt: Any, seconds: float) -> None:
    """Set the solver's own time option to at most ``seconds``."""
    option = _option_for(opt)
    options = getattr(opt, "options", None)
    if option is None or options is None:
        return
    current = options.get(option)
    try:
        current = float(current) if current is not None else None
    except (TypeError, ValueError):
        current = None
    options[option] = seconds if current is None else min(current, seconds)


def _is_executable(opt: Any) -> bool:
    try:
        from pyomo.opt.solver.shellcmd import SystemCallSolver
    except ImportError:  # pragma: no cover - Pyomo always ships it
        return False
    return isinstance(opt, SystemCallSolver)


def stopped_on_time(results: Any) -> bool:
    """The Pyomo results say the solver stopped on its time limit."""
    try:
        tc = str(results.solver.termination_condition)
    except AttributeError:
        return False
    return tc in ("maxTimeLimit", "TerminationCondition.maxTimeLimit")


def capped_solve(opt: Any, model: Any, *, what: str, **kwargs: Any) -> Any:
    """``opt.solve(model, **kwargs)`` under the Pyomo time cap; returns its results.

    ``what`` names the solve in the error (``"IPOPT on simple_open"``)."""
    with time_cap.pyomo_run(what):
        time_cap.check(f"the start of {what}")
        left = time_cap.remaining()
        if left is not None:
            limit_options(opt, max(left, 1.0))
            if _is_executable(opt) and "timelimit" not in kwargs:
                kwargs["timelimit"] = max(left, 1.0) + KILL_GRACE
        try:
            results = opt.solve(model, **kwargs)
        except subprocess.TimeoutExpired:
            time_cap.stop(f"{what} (the solver process was killed)")
            raise
        if left is not None and stopped_on_time(results):
            time_cap.stop(f"{what} (the solver stopped on its time limit)")
        time_cap.check(f"the end of {what}")
        return results

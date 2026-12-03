# A Pyomo run stops at three minutes: design

## Context

Pyomo solves are reached through `Exercise.run` (the driver flies a recipe whose
solvers are `solver/ipopt.py`, `solver/path_gtap.py`, a template's own solver
such as gtap6's `newton_relative`) and through older entry points called
directly by scripts and tests (`GTAPSolver.solve`, the PATH C API function
`_run_path_capi_nonlinear_full` with its IPOPT, `newton_tr`, PTC, GAMS and NEOS
routes, `PyomoBackend.solve`, the PEP Pyomo solver, and the latent
`gtap_julia`, `gtap_logvalue` and `gtap_loglevels` composers). Python cannot
interrupt a C call: a signal waits until the call returns.

## Approach

- **One clock per run.** `time_cap.pyomo_run(what)` sets a context variable
  with the start time and the limit; a nested call reuses it. `Exercise.run`
  opens it before the build, unless the template's `backend` is `"family"`, in
  which case it enters `time_cap.exempt()` and nothing inside opens a clock.
  Each solver entry point opens a clock too when none is open, so a solve
  outside an exercise is capped on its own (the measure there is one solve).
- **Checks.** `time_cap.check(where)` raises once the clock passed its limit:
  after the build, before each recipe step, before and after each solve,
  at the start and end of each Pyomo solver call, at each `newton_tr` step and
  each PTC step.
- **Solver limits.** `solver.capped.capped_solve(opt, model, what=...)` wraps
  every `SolverFactory(...).solve`: it sets IPOPT `max_wall_time` / PATH
  `time_limit` to the time left (never higher than a value already set), passes
  Pyomo's `timelimit` to an executable solver (Pyomo kills the process 15 s plus
  1 % after it), and raises when the solver reports `maxTimeLimit`, when the
  process was killed, or when it returns past the cap. The PATH C API gets a
  `time_limit` line in `PATH_CAPI_OPTIONS`; its code 5 (time limit) raises.
- **The error.** `PyomoTimeCapExceeded(BaseException)`: the driver turns a
  solver's `Exception` into an `"error: ..."` status and later periods still
  run; a `BaseException` is not caught there or by any `except Exception`
  fallback, and `finally` blocks (environment restores) still run.
- **The hook.** `scripts/dev/claude_hooks/block_slow_pyomo_run.py` loads
  `time_cap.py` by path (stdlib only) for `SLOW_PYOMO_DATASETS` and the allow
  key, splits the command at shell separators, and blocks a segment that runs
  Python (`python`, `pytest`, `uv run`, `make`, a `.py` script, after env
  assignments and wrappers such as `caffeinate` or `timeout`; a heredoc counts
  as part of its command) and names a slow dataset, unless it names `family` or
  `jax` or the command sets the allow key. Any error: exit 0.

## Alternatives considered

- A per-solve cap only: a recipe of five 2.5-minute solves is a 12-minute run.
- A watchdog thread that kills the process: it would kill a whole pytest
  session, and the solvers' own limits already stop a long solve cleanly.
- `signal.alarm`: does not interrupt C code and works only on the main thread.

## Verification

- `tests/core/test_time_cap.py`: the cap and its environment, the clock, an
  exercise that passes a tiny cap stops (build included), a family exercise and
  a run with the allow key do not, `newton_tr` stops between steps,
  `capped_solve` sets IPOPT's and PATH's limits and stops a slow or timed-out
  solve, the PATH C API options get a `time_limit`; a fake slow solve and a cap
  of 0.002 minutes keep the file at a few seconds.
- `tests/scripts/test_block_slow_pyomo_hook.py`: JSON in, exit code out, for
  blocked, allowed and malformed input.

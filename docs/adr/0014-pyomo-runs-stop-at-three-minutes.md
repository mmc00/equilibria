---
status: accepted
date: 2026-12-03
---

# A Pyomo run stops at three minutes

A run on the Pyomo backend may take at most 3 minutes; past that it stops with
`PyomoTimeCapExceeded`, whose message says to run it on JAX (`backend="family"`,
the `port-to-jax` skill). Pyomo is for debugging on small datasets; a large
dataset is measured on JAX, which is never capped. The rule holds for every agent
and every person, in code, not as advice: on 2026-12-03 hours were lost running
GTAP 6 20x41 on Pyomo (about 14 minutes per run, more than ten runs) when GTAP 7
20x41 takes 1.35 minutes on JAX.

The cap lives in one constant, `PYOMO_MAX_MINUTES` in
`src/equilibria/core/time_cap.py`. `EQUILIBRIA_PYOMO_MAX_MINUTES` may lower it;
it may raise it only together with `EQUILIBRIA_ALLOW_LARGE_PYOMO=1`, the key for
an exception the maintainer approved (alone, the key lifts the cap). A run is
`Exercise.run`, from the start of the model build to the end of its last period;
a Pyomo solver called outside an exercise (an old script, a direct
`GTAPSolver.solve` or PATH C API call) counts its own solve. The clock is checked
between the recipe's steps and around each solve, and the solvers get the time
left as their own limit: IPOPT `max_wall_time` plus Pyomo's `timelimit` (which
kills the executable), PATH `time_limit`, and a check at each step of
`newton_tr` and of the PTC loop. So a single 14-minute solve stops near 3
minutes; only one uninterruptible C call (one MUMPS factorization, one PyNumero
build) can run past the cap before the next check. `PyomoTimeCapExceeded` is a
`BaseException`, like `KeyboardInterrupt`, so no solver fallback written as
`except Exception` swallows it and starts another long solve.

A Claude Code PreToolUse hook (`scripts/dev/claude_hooks/block_slow_pyomo_run.py`)
blocks, before it starts, a command that runs Python on a dataset of
`SLOW_PYOMO_DATASETS` (`20x41`, next to the cap; 15x10 is left to the runtime
cap because its MCP runs take under 3 minutes) without naming the
family backend or the allow key, so not even the 3 minutes are lost.

## Considered Options

- **Advice in AGENTS.md and the skills only.** Rejected: advice was there and the
  hours were still lost.
- **A cap per solve only.** Rejected as the main measure: a recipe that solves
  five periods of 2.5 minutes each is a 12-minute run. Kept as the fallback for
  solves outside an exercise, the only clock those have.
- **A watchdog thread that kills the process.** Rejected for now: it would kill a
  whole pytest session, and Python cannot interrupt a C call anyway; the solvers'
  own limits stop a long solve cleanly.

## Consequences

- An existing run longer than 3 minutes on Pyomo stops unless it sets the allow
  key where it is invoked, with a comment saying why (the 20x41 benchmark
  `scripts/gtap/perf_budget_20x41.py`, the paper's Table 2 and 20x41 timing steps,
  the manual 20x41 phase-times workflow). Slow tests on large datasets fail at the
  cap; their family twins measure the same thing on JAX.
- GEMSIM, GAMS and NEOS runs are not Pyomo runs, and a NEOS or GAMS solve called
  from the PATH C API path is only checked when it returns.

## Sources

- The `pyomo-time-cap` change of the `solver` area (`specs/solver/`)
- ADR-0008 (the reference decides), ADR-0011 (the driver and the exercise)

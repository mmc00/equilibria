# Solver specification

Last synced: 2026-12-29

## Purpose

How equilibria solves a model: the Pyomo solvers (IPOPT, PATH, the PATH C
API), the Newton trust-region solver shared with the family (JAX) backend, the
family backend itself, and the limits a solve runs under.

## Scope

The code prefixes listed under `solver` in `specs/areas.toml`. The driver and
the recipe are the `blocks` area (`src/equilibria/core/`); a template's own
solve strategy is its template's area.

## Requirements

Add one block per behavior below this paragraph, in this form (the name is
the requirement's identity):

```markdown
### Requirement: <name>
Source: <issue, PR, ADR or paper that justifies it>

State the behavior in one or two sentences using "must" or "shall".
```

### Requirement: A Pyomo run stops at three minutes
Source: ADR-0014, decision of 2026-12-03

A run on the Pyomo backend must stop with `PyomoTimeCapExceeded` once it passes
`PYOMO_MAX_MINUTES` (3), counted for `Exercise.run` from the start of the model
build and for a Pyomo solve outside an exercise from the start of that solve;
the error must say to run it on JAX (`backend="family"`) or to set
`EQUILIBRIA_ALLOW_LARGE_PYOMO=1` for an approved exception, and no solver
fallback or driver status may swallow it.

- WHEN a Pyomo exercise's solve passes the cap THEN `run()` raises
  `PyomoTimeCapExceeded` and `codes` stays `None`.
- WHEN the model build alone passes the cap THEN the run stops right after it.
- WHEN the cap is not passed THEN the run's codes are as before.

### Requirement: A long solve stops at the cap
Source: ADR-0014

Every Pyomo solve must get the time left on the run's clock as its own limit
(IPOPT `max_wall_time` and Pyomo's `timelimit`, PATH `time_limit`, a check at
each `newton_tr` and PTC step), so a single solve longer than the cap stops at
the cap plus at most one uninterruptible call.

- WHEN `newton_tr` runs inside a clock that has passed its cap THEN it raises
  at the next step.
- WHEN IPOPT reports `maxTimeLimit` or its process is killed THEN the solve
  raises `PyomoTimeCapExceeded`.
- WHEN a solver option already sets a lower time limit THEN it is kept.

### Requirement: The cap is set in one place
Source: ADR-0014

The cap must be the constant `PYOMO_MAX_MINUTES`; `EQUILIBRIA_PYOMO_MAX_MINUTES`
may lower it, and may set any positive value only with
`EQUILIBRIA_ALLOW_LARGE_PYOMO=1`, which alone lifts the cap.

- WHEN `EQUILIBRIA_PYOMO_MAX_MINUTES=20` without the allow key THEN the cap is 3.
- WHEN the allow key is set THEN there is no cap, or exactly
  `EQUILIBRIA_PYOMO_MAX_MINUTES` when it is given.
- WHEN `EQUILIBRIA_PYOMO_MAX_MINUTES` is not a positive number THEN the run
  fails with `ValueError`.

### Requirement: The JAX backend is never capped
Source: ADR-0014

A run whose template's `backend` is `"family"` must never be capped, including
any Pyomo solve its build or recipe calls.

- WHEN a family exercise runs longer than the cap THEN it finishes normally.

### Requirement: A slow Pyomo command is blocked before it starts
Source: ADR-0014

The Claude Code PreToolUse hook must block (exit 2) a Bash command that, at
command position, runs Python on a dataset listed in `SLOW_PYOMO_DATASETS` next
to the cap, unless the command is a family (JAX) run or sets the allow key; it
must allow anything else and exit 0 on malformed input or its own error.

- WHEN the command is `uv run python scripts/gtap/phase_times.py gtap7_20x41`
  THEN the hook exits 2 with a message naming JAX and the allow key.
- WHEN the command names the dataset but runs no Python (`ls`, `grep`, a commit
  message) or runs it on the family backend THEN the hook exits 0.

### Requirement: The driver takes an optional camera
Source: MAR-218

`fly`, `fly_period` and `Exercise` must accept an optional camera and call it at
the start of each period, after its preparation, after its solve and at the end
of the run; without a camera the driver must behave exactly as before, and the
camera must not be active outside the run that received it.

- WHEN `Exercise(..., camera=c).run()` flies base, check and shock THEN `c` sees
  `start`, `prepared` and `solved` for each period, in order, then `final`.
- WHEN a run raises THEN no camera is active after it.

### Requirement: Pyomo photos can be retaken on the core
Source: MAR-218

`scripts/family/regen_photos.py` must rewrite any photo variant of
`family.photos.VARIANTS` from a run on the core driver, in the layout the family
tests read, with its `model_print.json` and `source.yaml`.

- WHEN the 3x3 photos are retaken on the data they were taken on THEN every A,
  B, P, S, final and settled value matches the frozen photos within 1e-9
  relative and B's pairing is equal; A2 is taken right before the solve, so it
  also holds what the last preparation steps write.

### Requirement: Any Pyomo template can have a prep snapshot
Source: MAR-218, maintainer decision of 2026-12-17

A Pyomo template must be able to record and check a prep snapshot: the hash of
every model component right before each solve and at the end of a run with a
fake solver; the check must name each component that changed and in which call.

- WHEN one coefficient of a `simple_open` block changes THEN its snapshot test
  fails naming that component.

### Requirement: A model can be checked on any dataset
Source: MAR-295, MAR-297

`equilibria.doctor.check_model(model, data)` must return one check each for calibration,
solution, Walras and homogeneity, and `equilibria doctor MODEL [DATA]` must print them
and exit with 1 when one fails. Homogeneity must compare each variable with the class
(nominal or real) written in the module, never with one read off the run.

- WHEN one flow of the dataset is 1 % off THEN calibration fails and names the
  equation, even if the solver finds an equilibrium.
- WHEN the numeraire rises 10 % and foreign saving is held in dollars THEN homogeneity
  fails and names a variable.
- WHEN a model is dynamic (MANAGE) THEN calibration and homogeneity are reported as not
  measured, with the reason, never as passed.
- WHEN a model gets a public door THEN `check_model` must know it.

### Requirement: PATH sees an error in a tiny variable
Source: decision of 2026-12-24

The scaled model given to PATH must measure a CDE share factor (`zcons`) whose starting
level is below 1e-6 in units of that level, and divide each row it enters by the row's
largest entry in those units, so that a wrong value of it is a residual above PATH's
tolerance. Every other column factor must be the variable's largest Jacobian entry.

- WHEN half the goods of a region have a SUBPAR of 1e-8 THEN the shock on Pyomo gives the
  same demand as with 1e-4, within 1e-3.
- WHEN no `zcons` is below 1e-6 THEN no row or column factor is above 1e6.

### Requirement: The JAX backend holds a tiny cell to its own size
Source: change tiny-cells-in-their-own-size, MAR-370

A period solved on the family backend must be reported as solved only when every row is
below 1e-3 in its own size: the residual over the largest term of the row at the start of
the solve, with each cell under 1 measured in units of its starting level (1e-12, one
dollar, at least). A point that passes the absolute tolerance and not this one must be
solved further with the cells in those units. If a row is still above the limit, the period
must end with code 2 and a warning that names the row.

- WHEN an export of 6 dollars is left at a negative value THEN the solve goes on, or the
  period is not reported as solved.
- WHEN every row is below the limit THEN there is no second solve and the point is the one
  Newton gave, bit for bit.

### Requirement: A JAX solve that no longer gets closer stops
Source: change unsolved-says-where, MAR-370

On the family backend a GTAP Newton solve must stop after 60 iterations in which the largest
residual did not fall by a tenth, and end with code 2. A solve that converges must give the
same point, bit for bit, as without this rule.

- WHEN the system has no solution THEN the solve ends before its 300 iterations.
- WHEN a solve converges with shorter pauses THEN its iterations and its point do not change.

### Requirement: A period that does not solve says where and what to try
Source: change unsolved-says-where, MAR-370

When a GTAP period does not solve on the family backend, the run must warn, log, and leave in
`codes[period]["why"]`: how much of the shock was solved, when it went in steps; whether the
last Newton step points at the whole economy of a country, at one commodity, or at nothing
clear; the unknowns stopped at their lower bound; and the equation furthest from holding.
`equilibria.doctor.check_run` and the error of `results()` must give the same text. It must not
call the place a proven cause.

- WHEN every cell of a country moves far more than those of the others and foreign saving is
  free (`capFlex`) THEN the text names the country and offers `capFix` as another assumption.
- WHEN the closure is already `capFix` THEN `capFix` is not offered.
- WHEN one commodity moves alone and its smallest producer sells less than 1 million dollars
  THEN the text names it and offers `drop_below`.
- WHEN every cell moves alike THEN the text says that the place is not known.

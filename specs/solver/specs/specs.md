# Solver specification

Last synced: 2026-12-03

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

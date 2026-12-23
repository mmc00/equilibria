# A Pyomo run stops at three minutes

## Why

On 2026-12-03 hours were lost running GTAP 6 20x41 on Pyomo (about 14 minutes
per run, more than ten runs) while GTAP 7 20x41 takes 1.35 minutes on JAX. The
advice to measure large datasets on JAX was there and was not followed. The
maintainer decided that a Pyomo run may take at most 3 minutes, always, for
every agent and person: past that it stops and says to run it on JAX.

## What changes

- A run on the Pyomo backend stops with `PyomoTimeCapExceeded` once it passes
  3 minutes (`PYOMO_MAX_MINUTES`, `src/equilibria/core/time_cap.py`), with a
  message to run it on JAX (`backend="family"`) or set the allow key.
- `EQUILIBRIA_PYOMO_MAX_MINUTES` may lower the cap; raising it, or lifting it,
  takes `EQUILIBRIA_ALLOW_LARGE_PYOMO=1`, an exception the maintainer approved.
- The family (JAX) backend is never capped.
- Every Pyomo solver gets the time left as its own limit, so one long solve
  stops at the cap too.
- A Claude Code PreToolUse hook blocks a Pyomo command naming a slow dataset
  (`20x41`, `15x10`) before it starts.
- The existing runs longer than 3 minutes either set the allow key where they
  are invoked, with a comment, or are listed for the maintainer.
- `AGENTS.md`, the skills `gams-to-blocks`, `gempack-to-blocks` and
  `port-to-jax`, and the JAX guide page say it.

## Issues

- Decision of the maintainer, 2026-12-03 (no issue yet).

## Impact (areas, ADRs)

`solver` (this change; new area baseline), `blocks` (`core/time_cap.py`,
`core/driver.py`, `core/exercise.py`), `templates/gtap` and `templates/pep`
(their Pyomo solve calls). Creates ADR-0014; relies on ADR-0011 (the exercise
is one run).

# Traps seen in the SIMPLE and GTAPCOUR ports (stretch 1)

Each line is a real failure with its fix. Worked example: `src/equilibria/templates/horridge_simple/`
and `tests/templates/horridge_simple/`.

## Reading the model

- A coefficient is part of the equation: a Formula coefficient is recomputed each step
  (current weights), an `(initial)` one is not. Writing a convenient index (a Laspeyres sum)
  and then blaming the reference for not matching it cost the most time in SIMPLE.
- "Path dependence" was the wrong word for `xgdp`: with one shock the equilibrium is a curve
  and the Divisia level is a unique function of the shock size; it just has no end-point form.
- Hard-coded constants in equations (0.5, 5.0) are not in the HAR: make them named parameters.
- σ = 1 is common in GEMPACK data (the linear form does not care): 2 of 5 goods in SIMPLE,
  20 and 40 goods in the 50- and 100-sector sets.
- Check the sign of every base level: the trade balance ratio is negative at base and the
  default lower bound (1e-5) silently breaks it.
- GEMPACK closures are square by construction: count rows against the endogenous list before
  assuming a Walras slack. A numeraire row on top of a fixed `phi` is one row too many.

## Zero data (ID01)

- Dead cells are not "cells no row reads": zero `X` cells are read by market rows, other
  shifters by the tree rows. Fix them by explicit ID01 rules from the share tables.
- A free zero cell with a row sits at its bound and costs IPOPT iterations: fix it at 0 and
  drop the row.
- Exclude a zero-base cell from the comparison by its data level, never by a solved level
  (6e-23 is not 0), and count the exclusions per variable.

## Harness

- Test the harness without a tolerance: feed it the reference as our shock period (gap 0),
  then move one cell (that cell is the worst).
- Every max-of-abs tracker needs a NaN guard.
- A post-solve step that fails sets its variable to NaN and logs it; it never returns silently.
- The variable map may not fit the names yaml of ADR-0009 (one row per equilibria family);
  SIMPLE keeps index templates in `parity.VARIABLES` because `XT` carries four TABLO variables.

## Repo and CI

- `plan_test_groups.py --refresh-files` cannot collect in a worktree without the GAMS data, and
  drops files that skip: add your lines by hand, sorted, and the durations too.
- Test basenames must be unique across `tests/`: five SIMPLE files clashed with MANAGE,
  simple_open and core; prefix with the model.
- A new area needs its codecov component (`scripts/dev/codecov_components.py`).
- The door test's template set (`tests/core/test_door_contract.py`) needs the new template.
- `ty` in CI: `.any(axis=)` returns a union; wrap it in `np.asarray`. Run the hooks and check
  the commit landed (`git commit -q` hid a failed hook once).
- A large dataset in CI can push the plan past `max-groups`: check `--explain` first; raising it
  is the owner's call.
- A jax `Illegal instruction` on a runner is a known flake outside the change: rerun the job once.
- Shared infrastructure (the period model's `exogenous()`) affects every model: test it early,
  and do not write "blocked by the framework" in a status before reading the code.

## Seen in the GTAPCOUR port

Worked example: `src/equilibria/templates/gtapcour/` and
`specs/templates/gtapcour/changes/archive/2026-12-05-gtapcour-levels-template/measurement.md`.

- GEMSIM walks a shock in equal amounts of the level per step, not equal ratios. Only the
  path sums show it (the CNT decomposition, 1.4 % off on one FTA run); end points match.
- A model on an older GTAP (6.1) has report forms the newer one changed (SX_IR without VST
  for non-margin goods, CNTalleffir over TRAD): copy them into the new template, do not
  touch the shared one.
- Two GEMPACK programs at the same steps (GEMSIM on the Mac, RunGTAP's exe on the VM) differ
  by up to 1.7e-4 points, both signs: run that check before calling a gap ours.
- At 20-40-60 GEMPACK's own step error on a +3714 % cell was 5.4e-3 points: record the large
  shocks at Gragg 40-80-120 too, in a new folder (never in one whose records hash it).
- A gap that falls 4x when our K doubles is our step error; judge it against the time cap,
  not the tolerance.
- The owner judged GTAPCOUR's percent cells on their level (1e-5 of `1 + x/100`), knowing it
  allows 1e-3 points near 0 %: explain such a rule with a numeric example, both sides.
- `spec_tools.py check-pr --base main` passed locally because the worktree had no `main`;
  CI uses `origin/main`. Editing a change's delta and archiving it in the same PR once
  failed spec-check (fixed: archived deltas are read from the archived copy).


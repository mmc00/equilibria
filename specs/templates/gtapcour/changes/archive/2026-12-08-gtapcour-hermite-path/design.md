# GTAPCOUR's shock path as a Hermite path design

## Context

A GTAPCOUR run on the family backend solves `check`, then the shock in K step
periods, twice (K and 2K), and combines the two by Richardson (`parity.richardson_run`).
Three things depend on the path: the three Divisia rows inside the solve
(`DivisiaRows`: `pfactwld`, `ppriv` and `psave`, a trapezoid between consecutive
periods), the Divisia reports (`div`) and the `(linear,change)` reports (`lin`),
both post-steps over the solved states (`gtap6.reports`). Every other model
variable is the same at the end of the path whatever K is: on `ftenfenr` the end
point moves by under 1e-8 between K = 32 and 64.

Measured in a scratch prototype (2026-12-07/08, family backend):

- the reports' integrand bends hard near the end of the path, so a trapezoid
  needs many steps; from one walk, Romberg over its own sub-grids already reaches
  today's two-walk accuracy at a third of the solves;
- with each node's derivative, a cubic Hermite fill between 16 nodes gives a
  worst gap of 7.1e-7 against a fine reference on `ftenfenr` (today's 96 solves:
  2.5e-6), and under 1e-5 on seven runs of every shock kind;
- the in-solve trapezoid leaves `psave` and `ppriv` 1e-10 to 1e-8 off at 16
  nodes, and the `(linear,change)` reports multiply that by values in millions
  (`CNTcgdsr` moved 8e-4): those three levels must be integrated again on the
  filled path;
- a node started from the prior node plus its tangent stalled at 3e-8: the solver
  takes row sizes at its start point, and `e_ppriv`'s log terms, exactly 0 at the
  seed, are 1e-9 at a predicted start, which turns 1e-16 noise into 3e-8. Sizes
  taken once remove it;
- derivatives from five-point differences across the nodes pass GEMSIM as the
  tangent solves did, at no cost, and a quadratic extrapolation from the three
  prior nodes starts each node 2 or 3 Newton iterations from its solution.

On the private case: 32/64 Richardson 29.9 minutes; Hermite 8 nodes 3.0 minutes
and 2.6 GB at 2e2035e2 (prototype 3.2),
every compared cell the same to the printed digits; a single jump did not converge
in 100 iterations (3.1 minutes); comex's GEMPACK reference run took 139 minutes.

## Approach

1. `gtap6.steps.extrapolate_from_priors`: a shock step after `seed_from_prior`.
   It sets every non-exogenous cell outside the Divisia carry from the prior path
   periods: `2 x1 - x2` with two, `3 x1 - 3 x2 + x3` with three or more. It does
   nothing for the first step.
2. `newton_family_relative(sizes="first")`: the row sizes of the first solve are
   kept for every later solve of the same solver (default `"start"`, as today).
3. `gtap6.hermite`: `node_derivatives` (five-point differences in the path
   parameter, one-sided at the ends; at least 5 intervals), `path_state` (the
   cubic Hermite state at a point of the path, in logs where both nodes are
   positive, coefficients rebuilt), `divisia_on_path` (the three in-solve Divisia
   levels integrated again on the filled path, Romberg over 32 sub-points an
   interval) and `hermite_results` (the reports on the filled path at three dense
   grids, combined by Romberg).
4. `gtapcour.parity.hermite_run(dataset, experiment, nodes=NODES)`: the run walked
   in `nodes` steps with the extrapolation and the solver above, returning
   `(Result, values, ends)` as `richardson_run`; `NODES = 8`. The family tests use
   it; Pyomo keeps `richardson_run`.

## Alternatives considered

- **Romberg over the sub-grids of one walk** (no derivatives): 32 solves for
  today's accuracy. Kept as the fallback, rejected for cost.
- **A levels form for each welfare component**: there is none. Each component is a
  line integral of a form that is not exact; only their sum (EV) has a levels form.
- **Tangents from the factorized Jacobian**: exact, but one more factorization per
  node; the node differences pass the same gates for free.
- **Fewer report points or a coarser grid**: chosen after measuring
  (`hermite_results` grid sizes are constants with their evidence).

## Verification

- Unit tests: `node_derivatives` exact on a cubic, `path_state` returns the nodes,
  `hermite_results` equals `results` when the nodes are the dense grid,
  `extrapolate_from_priors` exact on a quadratic path, fewer than 5 intervals raise.
- `tests/family/test_gtapcour_gempack_parity.py`: all 17 runs of `gtapcour_28x3`
  pass the parity tolerance with no cell exception through `hermite_run`.
- The private case through `hermite_run` gives the same gaps as 32/64.
- Time and memory of every run measured at a clean SHA.

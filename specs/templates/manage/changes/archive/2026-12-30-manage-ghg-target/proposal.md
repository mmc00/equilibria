# An emission target in MANAGE

## Why

MANAGE's upstream has a shock file that fixes total greenhouse gases and lets the emission tax
follow (`redGhg.inc`). The template refused any emission tax.

## What changes

- The rows of the emission tax (rate, real rate, revenue) and its term in three prices: the goods
  an agent buys, the factors an activity uses, and its output. They are in the model only with a
  target; the baseline's 9,452 rows do not change.
- `MANAGEClosureConfig.ghg_target(cut)`, `MANAGEData.ghg_target(cut)` and
  `shocks.target_exercise(cut, last)`.
- A recorded GAMS run to 2030, `ghg_target_10`.
- On JAX, a year is tried with whole Newton steps before the trust region: with the tax the
  trust region rejects good steps, since a few badly scaled rows make the residual rise before it
  falls (over a minute for 2015, against 0.4 s a step).

Not here: a target in the door `equilibria.manage`, whose data stop in 2015, and a path other than
upstream's.

## Issues

MAR-269.

## Impact (areas, ADRs)

`templates/manage`, `solver/newton_family`. ADR-0003, ADR-0011, ADR-0012.

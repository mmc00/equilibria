# GTAPCOUR on the family (JAX) backend design

## Context

The `port-to-jax` skill, stretch 2, on the route gtap6 took
(`specs/templates/gtap6/changes/archive/2026-12-04-gtap6-jax/`): GTAPCOUR is
gtap6's stack plus three blocks, its closure fixes single cells, and its
recipe, steps and reports use only the `PeriodModel` protocol.

## Approach

- `Gtapcour.build()` on the family backend records the blocks and calls
  `gtap6.family.build_family` with the cells `period_model()` fixes, in its
  order: the closure's cells (`cmf.expected_cells`), the Divisia carry
  cells, then the zero-data cells. A closure cell with an empty index on a
  variable with a domain (`cgdslack`) is the whole variable, as Pyomo's
  `fix()` on an indexed component.
- `default_recipe()` and `run_exercise(backend=...)` use gtap6's
  `newton_family_relative` on the family backend.
- `parity.richardson_run(backend=...)`; `parity.STEPS_FAMILY` walks the five
  FTA runs in 16/32 steps, and `compare_run` on the family backend takes no
  `CELL_EXCEPTIONS`.

## Alternatives considered

- GTAP 7's family route: GTAP-7-specific (closure tables, `newton_gtap`).
- The FTA runs at 8/16 on JAX with the exception kept: the maintainer chose
  to drop it on JAX (2026-12-05).

## Verification

`tests/family/test_gtapcour_family.py` (rungs 1 to 4) and
`tests/family/test_gtapcour_gempack_parity.py` (every run against GEMPACK
and against the Pyomo route). Scratch measurement at 5af4aeda: endow_enfenr
at K = 4 0.19 minutes on JAX against 0.28 on Pyomo, report gap 1.4e-8 points
(about 1e-10 of the level); ftenfenr at 16/32 0.78 minutes, 0.95 GiB, no
cell over the tolerance, qiw(sgp,MOR) inside it.

## Decisions (maintainer, 2026-12-06)

1. JAX against Pyomo: every cell of every period within 1e-9 of
   `|JAX - Pyomo| / max(|Pyomo|, 1)`, as gtap6.
2. Against GEMPACK the family backend keeps the Pyomo tolerance; the five
   FTA runs walk 16/32 steps with no exception (the exception stays on
   Pyomo).
3. Three family runs in PR CI (one endow, one ml, one FTA); the other 14 are
   `slow` and run locally.

## Measured at 22a246f4

All 42 family tests pass (`EQUILIBRIA_RUN_SLOW=1`, the `eq-mumps` env with
MUMPS, 2026-12-06): 11.3 minutes in all, at most 1.74 GiB resident. Against
GEMPACK, 7.5 to 8.8 seconds a run at 4/8 and 32.1 to 32.7 at 16/32 (the
FTA runs), no cell exception; against Pyomo (4-step path) every cell within
1e-9, 24 seconds a run at most, both backends included.

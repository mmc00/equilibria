# GTAP 6.2 on the family (JAX) backend design

## Context

The `port-to-jax` skill, stretch 2: the generic family route of `simple_open`
(`build_arrays`, `GenericFamilyPeriodModel`), not GTAP 7's route. GTAP 6.2's
closure fixes single cells (the `run.cmf` exogenous list, the Divisia carry
cells, the zero-data cells) and drops zero-data rows; its rows span 12 orders
of magnitude.

## Approach

- `Gtap6.build()` on the family backend records the blocks, fixes the cells
  the Pyomo `period_model()` fixes, in its order, and keeps its dropped rows
  inactive in every period (`gtap6/family.py`, `Gtap6FamilyPeriodModel`: cell
  exogenous set, dead rows). `zero_data_cells` serves both backends.
- `newton_family_relative` (`gtap6/recipe.py`) scales each row by
  `record_size`, the `size` of `newton_relative` on the recorded trees.
- The recipe and steps are unchanged; they use only the `PeriodModel` protocol.

## Alternatives considered

- The shared `newton_family` (absolute 1e-10): it converges on 3x3 and 10x7,
  but an absolute tolerance leaves 20x41's tiny flows (down to 3e-27)
  unsolved (`recipe.py`, `ZERO_ROW`).
- GTAP 7's family route: GTAP-7-specific (closure tables, `newton_gtap`).

## Verification

`tests/family/test_gtap6_family.py` (the skill's rungs 1 to 4) and
`tests/family/test_gtap6_gemsim_parity.py` (every run of 3x3 and 10x7 against
GEMSIM and against Pyomo; 20x41 `slow`, local only).
`scripts/gempack/measure_gtap6_family_gap.py` measures both gaps.

## Decisions (maintainer, 2026-12-04)

1. JAX against Pyomo: every cell of every period of both paths (K = 2 and
   K = 4) within 1e-9 of `|JAX - Pyomo| / max(|Pyomo|, 1)`. Measured at
   16718a10: worst 8.2e-11 (10x7 prod, `PFACTREAL(Land,USA)`).
2. Rung 2 (`check` against `base`): 1e-5, relative and absolute. The base
   point does not solve the rows exactly because the GTAP 6 HAR data are
   float32 (base residual 1.78e-6 on 3x3 and 1.40e-6 on 10x7, identical on the
   Pyomo route), so `check` solves to within 1.1e-6 of `base` on both
   backends; 1e-5 is above that measured gap, and simple_open's 1e-9 cannot
   hold here.
3. Against GEMSIM the family backend keeps the Pyomo bounds unchanged
   (design of gtap6-levels-template, Decisions 2026-12-03).

## gtap6_20x41 on JAX (measured, f588873f)

All 10 runs pass `test_family_matches_gemsim` at those bounds (the tariff
runs against GEMSIM's 20-40-60 runs), one run at a time on the Mac, eq-mumps
Python with MUMPS: 2.4 to 3.0 minutes and 2.0 to 2.6 GB peak (maximum resident
set) per run, Richardson K = 2 and K = 4 included. The Pyomo route took about
14 minutes and 9 GB per run on the same Mac. The cases stay `slow` (local
only) for now: ten runs would add about 25 minutes to CI.

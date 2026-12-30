# GTAP: the single-file model is gone

## Why

The blocks are the model (ADR-0001). No gate had read the old single-file model
`gtap_model_equations.py` since the `nl` gate moved to the blocks, but the file and what
only served it were still in the package, about 18,000 lines. `run_gtap.py` and the parity
adapter still solved it, and no longer gave GAMS's numbers.

## What changes

- `GTAPModelEquations`, `run_gtap.py`, `gtap_parity_pipeline`, `parity_adapter`,
  `calibration_compare`, the unused altertax helpers and their tests are deleted.
  `variable_snapshot.py` keeps the part that PATH reads for its optional warm start.
- `GTAPMultiPeriodModel` no longer builds a single-period model by itself; the block class
  does. `EQUILIBRIA_GTAP_REF_MODEL` is gone: the reference model always comes from the blocks.
- The tests that compared the blocks with the old model are deleted. The gates compare the
  blocks with GAMS and GEMPACK, equation by equation too (`nl`).

The blocks do not change: `gtap7_10x7` gives the same 37,656 rows, with the same hash.

## Issues

MAR-402, MAR-210.

## Impact (areas, ADRs)

`templates/gtap`, `solver`, `family`. ADR-0001 records the end of the road for GTAP.
`GTAPModelEquations` was not one of the stable names (ADR-0017).

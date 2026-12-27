# pep-recorded-gams-parity

Source: MAR-305

## Why

The tests that compare the MCP form of PEP with GAMS read result files that git ignores, so they
skipped with no failure everywhere but on one machine. No pull request checked the parity that
the documentation states.

## What

- The GAMS results of the base and of the 25 % cut of the export tax are recorded in
  `data/pep/pep2/`, with the programs and the script that produce them in `data/pep/gams/`.
- The tests read them with no GAMS, compare every cell and fail when one is missing.

## Out of scope

- Any change to the model.

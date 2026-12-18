# Free GTAP 10A datasets for gtap6 and gtap7

## Why

The twelve GTAP aggregations under `data/gtap6/gtap6_*` and `data/gtap7/gtap7_*`
(3x3, 3x4, 5x5, 10x7, 15x10, 20x41) come from GTAP 11, which the repository may
not redistribute. Their recorded references were made partly with a GEMPACK
licence that the project does not hold. The repository and the package need
datasets anyone may use, and references anyone with the free RunGTAP can
reproduce.

## What changes

- Each of the twelve datasets is rebuilt, under the same name and size, from
  GTAP 10A (2014 reference year, `v10A_2014_Jan2020`), aggregated on the
  Windows VM with the free GTAPAgg2 batch tool and the repository's own
  mapping files. The tools that make them live in the repository and are
  recorded with `write_source`; `source.yaml` cites Aguiar et al. (2019).
- The gtap6 bases have `ESBM = 2 * ESBD`, so that RunGTAP's GTAP 6.2 program
  (`CORRSENS\gtap.exe`, which computes ESUBM as twice ESUBD) is exactly GTAP 6.2.
- Every reference result of these datasets is re-recorded on the new data:
  GEMPACK references with RunGTAP 3.75's own programs (no GEMPACK licence),
  GAMS references with GAMS, equilibria photos with equilibria.
- Every pinned number that depends on the data (cell counts, approved cell
  exceptions, measured docs, quickstart outputs, paper tables) is re-measured.
  A new cell exception needs the maintainer's approval, as today (ADR-0008).
- One pull request per dataset size; a size's new data and references replace
  the old ones in the same pull request.

Out of scope: rewriting git history, the GitHub purge, PyPI, GitHub releases
and Zenodo. They follow this change and each needs the maintainer's approval.

## Issues

- MAR-326 (this change). Related: MAR-337 (history purge, after this change).
- One issue per pull request of `design.md`, opened when the design is approved.

## Impact (areas, ADRs)

- Areas: `data` (datasets, references, tools), `templates/gtap` and
  `templates/gtap6` (pinned counts and exceptions in tests), `parity` (gates and
  measured docs), docs and the paper tables.
- Relies on ADR-0008 (the reference models decide), ADR-0010 (`source.yaml`)
  and ADR-0014 (Pyomo time cap: the large sizes are measured on JAX).

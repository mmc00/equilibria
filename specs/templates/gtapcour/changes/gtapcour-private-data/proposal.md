# GTAPCOUR on a private GTAP database

## Why

GTAPCOUR matches GEMPACK on one database only, `gtapcour_28x3`. A second
database with other sizes, other zero-data patterns and another closure is the
real test of the port (MAR-290, task 2). The comex_gtap project holds about 35
complete GTAPCOUR runs on GTAP-licensed aggregations. They can verify the port
but can never enter the repo. The first case is Turkey's `policy_run_pond_a`
(solution `tur_pond_a`); the others follow only if it closes. It was planned
as `tur_bal`, whose fine run the licence-free VM cannot make (maintainer,
2026-12-07).

## What changes

- A GTAPCOUR database can be loaded from a folder outside `data/`, as well as
  by dataset name.
- The template takes a closure read from a Command file, with its swaps, as
  well as one of the six named closures.
- The shared Command-file reader reads a shock from a HAR file
  (`shock v = file f header "h";`).
- A private parity test runs `pond_a` on the family (JAX) backend against
  comex's finer run of the same case (Gragg 2-4-6, 12 subintervals). It reads its folder from
  `EQUILIBRIA_COMEX_DATA` and skips when the variable or the folder is missing.
- The coarse comex run (Gragg 2-4-6, 8 subintervals) is compared with the fine
  one to measure GEMPACK's own error before any gap is called ours.

Nothing from the private database (sets, values, results) goes in the repo,
CI, a PR or this change: only method, sizes of gaps and pass or fail.

## Issues

MAR-290 (task 2).

## Impact (areas, ADRs)

`templates/gtapcour`, the shared GEMPACK Command-file reader
(`babel/gempack/cmf.py`). Relies on ADR-0008 (the reference decides), ADR-0010
(sources; a private folder is the documented exception, not a `source.yaml`)
and ADR-0011. Creates no ADR.

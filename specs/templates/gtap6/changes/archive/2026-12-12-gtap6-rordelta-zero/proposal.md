# RORDELTA = 0 in GTAP 6

## Why

`GlobalBank` read the dataset's RDLT and built the RORDELTA = 1 form whatever
it said. Every gtap6 dataset has RDLT = 1, so it never showed; BOOK3X3
(`gtapcour_3x3`, RDLT = 0) missed gtapcour.exe in about 160 cells of every run.

## What changes

- With RDLT = 0, RORGLOBAL is `QCGDS - delta KB = NI0 GCGDS CGDSLACK` (each
  region keeps its share of global net investment); `GCGDS` is free in RORG's
  place and RORG is held at 1.
- The report computes `rorg` as GLOBALINV's NETINV-weighted Divisia of `rore`.
- An RDLT other than 0 or 1 raises.

## Issues

MAR-290.

## Impact (areas, ADRs)

`templates/gtap6` and, through the shared block, `templates/gtapcour`. Relies on
ADR-0008. Creates no ADR.

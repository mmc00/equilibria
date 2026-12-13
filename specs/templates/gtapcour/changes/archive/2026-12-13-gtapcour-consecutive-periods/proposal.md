# GTAPCOUR in consecutive periods

## Why

Every GTAPCOUR run compared so far is one shock from the base data. MAR-290
part 4 asks for a second shock that starts from the data the first one left,
as RunGTAP does when a run reads another run's updated data.

## What changes

- Two GEMPACK chains on `gtapcour_10x10` (TP07), one per closure (enfenr,
  nefenr; maintainer, 2026-12-13): period 1 is the FTA run already recorded
  (`gempack_ftenfenr`, `gempack_ftnefenr`); period 2 is the productivity shock
  (`aoall(NOLI_SECT,"CHN")` +2 %) solved by RunGTAP's gtapcour.exe on period
  1's `updated.har`, at Gragg 20-40-60.
- The tools that write and record period 2 live in a new folder,
  `data/gtapcour_periods/`, so that no existing record goes stale.
- `gtapcour.periods` writes the database a run left (gtap6's updated value
  headers, change gtap6-updated-database, plus `CVR` and `SCAL`) and runs
  period 2 on it, calibrated again as GEMPACK does; both chains match at the
  parity tolerance of `gtapcour_28x3`.
- `cmf.experiments` lists single-shock runs only: period 2 of a chain is not
  one.

## Issues

MAR-290 (part 4).

## Impact (areas, ADRs)

`templates/gtapcour`, `templates/gtap6` (change gtap6-updated-database).
Relies on ADR-0006 (blocks do not know periods), ADR-0008, ADR-0010,
ADR-0011. Creates no ADR.

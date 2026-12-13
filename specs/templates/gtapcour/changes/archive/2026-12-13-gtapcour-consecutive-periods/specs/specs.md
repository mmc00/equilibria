## ADDED Requirements

### Requirement: Consecutive periods on gtapcour_10x10
Source: change gtapcour-consecutive-periods, change gtap6-updated-database, MAR-290

`gtapcour.periods.next_database` must write the database a run left (gtap6's
updated value headers, and `CVR` and `SCAL` at the end of the run) as a folder
`load_gtapcour` reads, and `chain_run` must run a second Command file on it on
the family backend, calibrated again on that database as GEMPACK does. On
`gtapcour_10x10`, the period-1 database of the FTA run must be within the
`updated.har` tolerance of RunGTAP's gtapcour.exe, and the productivity shock
(`aoall(NOLI_SECT,"CHN")` +2 %) run after the FTA, in the enfenr and in the
nefenr closure, must match every compared cell of gtapcour.exe's chain
(period 2 solved on period 1's `updated.har`, `gempack` records at Gragg
20-40-60) at the parity tolerance of `gtapcour_28x3`, with no cell exception.

## MODIFIED Requirements

## REMOVED Requirements

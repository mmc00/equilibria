# GTAPCOUR on public RunGTAP datasets

## Why

GTAPCOUR was tested on one dataset, `gtapcour_28x3`. MAR-290 asked for another
one, recorded with GEMPACK.

## What changes

- `gtapcour_3x3` (BOOK3X3) and `gtapcour_10x10` (TP07), public RunGTAP data
  with GTAPCOUR's Cournot headers added (OLIG; CVR and SCAL copied from
  analogue 28x3 cells; ESBD set to ESBM), built by
  `data/gtapcour_datasets/tools/build_data.py`.
- Six runs each (FTA, multilateral -30 %, productivity, in the nefenr and
  enfenr closures), recorded with RunGTAP's gtapcour.exe at Gragg 20-40-60.
- A dataset with no GEMSIM runs reads gtapcour.exe's runs as its main runs.
- Not ASA7X5: its saving is 1.9e-5 over net investment in RunGTAP's own file;
  GEMPACK starts from the data as they are while a levels model balances them.

## Issues

MAR-290.

## Impact (areas, ADRs)

`templates/gtapcour`, `templates/gtap6` (RORDELTA = 0, change
gtap6-rordelta-zero). Relies on ADR-0008, ADR-0010. Creates no ADR.

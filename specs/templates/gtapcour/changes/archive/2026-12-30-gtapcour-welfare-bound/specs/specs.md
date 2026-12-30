# Deltas: gtapcour-welfare-bound

## MODIFIED Requirements

### Requirement: Parity with GEMSIM in every GTAPCOUR run
Source: change gtapcour-levels-template, change gtapcour-welfare-bound, change gtapcour-hermite-path, ADR-0008, ADR-0009

Every compared cell with non-zero base data of every reported variable must
match the reference's `sl4dump.har` and `updated.har` for the 17 `gemsim`
runs of `gtapcour_28x3` (the five FTA runs against RunGTAP's gtapcour.exe at
Gragg 40-80-120), at the maintainer's tolerance (2026-12-05, measurement.md):
a percent or Divisia cell within 1e-5 of its level (1 + x/100), or within
1e-4 points below -90 %; an updated.har value within 1e-5 relative; a cell of
the EV or its decomposition (`EV`, `EV_ALT`, `CNT*`, `WEV`, `WEV_ALT`) within 1e-6 of
its region's base income; the other (change) variables reported with no bound. The one exception,
qiw(sgp,MOR) in the five FTA runs at 1.5e-3 points, holds on Pyomo only: the
JAX port must walk every run as a Hermite path and drop it. The parity map must
go by header name and map the truncated `CNTtech_*` headers by shape.

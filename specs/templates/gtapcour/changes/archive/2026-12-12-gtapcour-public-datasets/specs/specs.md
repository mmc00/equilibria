## ADDED Requirements

### Requirement: Parity on public RunGTAP datasets
Source: change gtapcour-public-datasets, MAR-290

Every compared cell of the six runs of `gtapcour_3x3` and of `gtapcour_10x10`
must match RunGTAP's gtapcour.exe (`gempack` records at Gragg 20-40-60) at the
parity tolerance of `gtapcour_28x3`, on the family backend with no cell
exception, and one `gtapcour_3x3` run must match the Pyomo route within 1e-9.
A dataset with no GEMSIM runs must read gtapcour.exe's 20-40-60 runs as its
recorded runs.

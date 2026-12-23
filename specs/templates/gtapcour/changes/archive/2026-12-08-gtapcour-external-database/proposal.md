# GTAPCOUR on a database outside data/

## Why

GTAPCOUR runs only on `gtapcour_28x3` and the six closures of its recorded runs.
A user's own GTAPCOUR database lives outside the repository, and its Command file
may swap cells into a closure that is none of the six names.

## What changes

- A GTAPCOUR database can be loaded from a folder outside `data/`.
- The template takes a closure read from a Command file, with its swaps, as well
  as one of the six named closures.
- The shared Command-file reader reads a shock from a HAR file
  (`shock v = file f header "h";`) and a swap in either order.
- The parity harness (`run_exercise`, `richardson_run`, `compare_run`) takes a
  folder, a Command-file run and the reference's folder.
- The loader reads OLIG stored with a size-1 second axis, as GEMPACK does; the
  calibration reads ESUBD only when ESUBD != ESUBM, as GEMPACK does; the Cournot
  block puts no floor on SCALE, CDR and CV, as GEMPACK bounds none.

## Issues

MAR-290.

## Impact (areas, ADRs)

`templates/gtapcour`, the shared GEMPACK Command-file reader
(`babel/gempack/cmf.py`). Relies on ADR-0008 and ADR-0011. Creates no ADR.

## ADDED Requirements

### Requirement: A wrong base does not load
Source: MAR-330, change gtapcour-load-time-data-checks

`load_gtapcour` must make GTAP 6's checks of the base and raise a `ValueError` that names
the file when `OLIG` is missing or marks no good, or when `CVR` or `SCAL` is missing, is
negative, or is not over the goods `OLIG` marks, in their order. A `CVR` that is not below
the perceived elasticity must raise at the calibration, with its cell and both numbers.

- WHEN a base recorded in `data/gtapcour/`, or the updated base of a recorded GEMPACK run,
  is loaded THEN it passes.
- WHEN `OLIG` marks another good, or one more THEN the load fails and names `CVR`.

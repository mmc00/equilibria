## ADDED Requirements

### Requirement: A GTAP v7 base in GDX with wrong data does not load
Source: MAR-330, change gdx-load-time-data-checks

`GTAPParameters.load_from_gdx`, and `load_from_gdx` of its flows and of its elasticities, must
make the checks of `load_from_har`, with the same limits, and raise one `ValueError` that names
the file and lists the problems in it. `SUBPAR` is required. A cell with a label that is not in
the sets, and a name that is not in capitals, must be errors.

- WHEN a base of `data/gtap7/9x10/` is read THEN it loads.
- WHEN a cell is absent THEN it is zero: GDX does not write the zeros.
- WHEN the flows have no elasticities, in their file or in `default-9x10.gdx` next to it, THEN
  the load fails.

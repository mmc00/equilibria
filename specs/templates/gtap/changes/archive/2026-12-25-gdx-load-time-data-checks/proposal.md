# GTAP v7: a wrong base in GDX does not load

## Why

The change of 2026-12-24 checks a base read from HAR and leaves out the GDX route. There, a
base without its file of elasticities loaded with all of them empty and no warning.

## What changes

- `gtap_data_checks.py` turns the parameters of a GDX file into arrays over the sets of the
  base and gives them to the checks of HAR.
- The limits do not change. They were measured first on nine GDX files of the seven sizes in
  `data/gtap7/`: the flows of all of them pass.

Not here: a base read from GDX and from HAR still differ in some values the checks do not
look at, such as the mobile factors.

## Issues

MAR-330 (the last format).

## Impact (areas, ADRs)

`templates/gtap`. No ADR.

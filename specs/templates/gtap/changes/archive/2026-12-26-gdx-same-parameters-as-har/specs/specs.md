## ADDED Requirements

### Requirement: A GTAP v7 base gives the same parameters from GDX as from HAR
Source: MAR-379, change gdx-same-parameters-as-har

`GTAPParameters.load_from_gdx` must give the sets, elasticities, flows and tax rates that
`load_from_har` gives for the same base. The kind of each factor must come from the sets
`ENDWM` and `ENDWS` of the file, or of the file of sets next to it (`sets-9x10.gdx` for
`basedata-9x10.gdx`); a fixed factor is in neither `mf` nor `sf`. With no such set, a factor
with an `ETRAE` (without one, land) must move in part, natural resources must be fixed, and
the rest must move freely.

- WHEN `data/gtap7/9x10/`, or 10x7 written as GDX, is read from the two formats THEN the
  parameters are equal.
- WHEN `ESUBG`, `RORFLEX` or `ESUBS` is not 1, 10 or 1, or a `SUBPAR` is zero, THEN the value
  of the file is used.

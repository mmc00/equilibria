# Deltas: stable names

## MODIFIED Requirements

### Requirement: GTAP 6.2 from blocks in levels
Source: change gtap6-levels-template, ADR-0001, ADR-0011

`GTAP6(dataset=..., closure=...)` must build Purdue's GTAP 6.2 (`gtap.tab`) in
levels from blocks on Pyomo for `gtap6_3x3`, `gtap6_10x7` and `gtap6_20x41`
with no code change between datasets, with every base market price equal to 1,
and its recipe must run `base` (calibrate), `check` (replicate) and the shock
in `step` periods.

### Requirement: GTAP 6.2 on the family backend
Source: change gtap6-jax, ADR-0011, ADR-0014

`GTAP6(backend="family")` must run every recipe of the template with no Pyomo
model, with the same fixed cells and active rows as the Pyomo single-period
model, and every recorded GEMSIM run of `gtap6_3x3` and `gtap6_10x7` must pass
the template's GEMSIM bounds and match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded GEMSIM run of `gtap6_20x41` must pass the GEMSIM bounds on the family
backend (local, `slow`). Pyomo must stay the default backend.

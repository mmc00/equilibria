## ADDED Requirements

### Requirement: GTAP 6.2 on the family backend
Source: change gtap6-jax, ADR-0011, ADR-0014

`Gtap6(backend="family")` must run every recipe of the template with no Pyomo
model, with the same fixed cells and active rows as the Pyomo single-period
model, and every recorded GEMSIM run of `gtap6_3x3` and `gtap6_10x7` must pass
the template's GEMSIM bounds and match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded GEMSIM run of `gtap6_20x41` must pass the GEMSIM bounds on the family
backend (local, `slow`). Pyomo must stay the default backend.

## MODIFIED Requirements

## REMOVED Requirements

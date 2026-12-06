## ADDED Requirements

### Requirement: GTAPCOUR on the family backend
Source: change gtapcour-jax, ADR-0011, ADR-0014

`Gtapcour(backend="family")` must run every recipe of the template with no
Pyomo model, with the same fixed cells and active rows as the Pyomo
single-period model, and must match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded run of `gtapcour_28x3` must pass the parity tolerance on the family
backend with no cell exception, the five FTA runs walked in 16/32 steps.
Pyomo must stay the default backend.

## MODIFIED Requirements

## REMOVED Requirements

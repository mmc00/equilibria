# Delta: templates/manage

## ADDED Requirements

### Requirement: MANAGE runs on JAX with the same numbers
Source: MAR-368, change manage-jax, ADR-0011, ADR-0014

`MANAGE(backend="family")` must run every recipe of the template (one year, several years, the
shocks, a policy over several years) with no Pyomo model. The default backend stays Pyomo.

- WHEN the model is built THEN its exogenous cells, and the cells no row reads, are the ones of
  the Pyomo route.
- WHEN a recorded GAMS run is repeated on JAX THEN every cell matches at the tolerance of the
  Pyomo route.
- WHEN a year or a shock is solved THEN it is walked in steps from last year's solution
  (`continuation.by_continuation`), and a step that does not converge, or where a quantity or a
  price changes sign, is taken again at half its length.
- WHEN no step length avoids it THEN the year's status says so; it is never `optimal`.

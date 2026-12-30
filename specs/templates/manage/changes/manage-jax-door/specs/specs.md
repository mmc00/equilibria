# Delta: templates/manage

## ADDED Requirements

### Requirement: A result can be checked with shorter steps
Source: MAR-368, change manage-jax-door

The equations of a year can hold at more than one point, and a false one can have every sign
right. `equilibria.manage.check_steps(ex)` must solve a run exercise again with shorter steps and
return the cells that changed.

- WHEN both runs reach the same point THEN the table is empty.
- WHEN a cell changed THEN it is listed with both values and a WARNING is logged.
- WHEN there are no steps to shorten, or either run did not solve, THEN it raises; it never
  returns an empty table.

## MODIFIED Requirements

### Requirement: MANAGE runs on JAX with the same numbers
Source: MAR-368, change manage-jax, change manage-jax-door, ADR-0011, ADR-0014

`MANAGE(backend="family")` must run every recipe of the template (one year, several years, the
shocks, a policy over several years) with no Pyomo model. The default backend stays Pyomo.

- WHEN a recipe is given no solver and no strategy THEN it uses those of the model's backend: the
  exercise is the same on both, but for `backend`.
- WHEN the model is built THEN its exogenous cells, and the cells no row reads, are the ones of
  the Pyomo route.
- WHEN a recorded GAMS run is repeated on JAX, also with `equilibria.manage.replicate(name,
  backend="family")`, THEN every cell matches at the tolerance of the Pyomo route.
- WHEN a year or a shock is solved THEN it is walked in steps from last year's solution
  (`continuation.Continuation`), and a step that does not converge, or where a quantity or a
  price changes sign, is taken again at half its length.
- WHEN no step length avoids it THEN the year's status says so; it is never `optimal`.

## REMOVED Requirements

### Requirement: ManageTemplate stays pending until it has a closure class
Reason: MANAGE has its closure class and its door, `equilibria.manage`, since change manage-shocks-and-door.

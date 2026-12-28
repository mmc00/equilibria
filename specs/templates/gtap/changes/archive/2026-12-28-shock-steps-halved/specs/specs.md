## REMOVED Requirements

### Requirement: A shock Newton does not reach is tried in two steps

Replaced by "A shock Newton does not reach is tried in steps".

## ADDED Requirements

### Requirement: A shock Newton does not reach is tried in steps
Source: changes shock-retry-in-steps (MAR-371) and shock-steps-halved (MAR-370)

On the family backend, `gtap_static()` without `shock_steps` must solve the shock in one
go. When that solve does not converge it must warn, put the shock period back at the point
the solve started from, and solve the shock in steps of half of it. A step that does not
converge must be tried again at half its length from the last point solved, down to 0.0625
of the shock. The Pyomo backend and a run with `trade_balance` (ALTERTAX, where one failed
solve fails the run) must keep their one solve.

- WHEN the one solve converges THEN there is no second one and no warning.
- WHEN the step from 0.5 to 1 does not converge THEN 0.75 is solved next, from 0.5.
- WHEN a step of 0.0625 does not converge either THEN the period reports the status of that
  step, with the shocked cells at the full shock.

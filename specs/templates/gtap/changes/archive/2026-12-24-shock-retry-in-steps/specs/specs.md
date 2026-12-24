## ADDED Requirements

### Requirement: A shock Newton does not reach is tried in two steps
Source: change shock-retry-in-steps, MAR-371

On the family backend, `gtap_static()` without `shock_steps` must solve the shock in one
go. When that solve does not converge it must warn, put the shock period back at the point
the solve started from, and solve half the shock and then all of it. The Pyomo backend
and a run with `trade_balance` (ALTERTAX, where one failed solve fails the run) must keep
their one solve.

- WHEN the one solve converges THEN there is no second one and no warning.
- WHEN the steps do not converge either THEN the period reports the status of the step
  that failed, with the shocked cells at the full shock.

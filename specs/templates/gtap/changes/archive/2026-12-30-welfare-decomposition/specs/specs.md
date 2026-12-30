# Deltas: welfare-decomposition

## ADDED Requirements

### Requirement: The EV is split into its sources as GEMPACK does
Source: change welfare-decomposition

`equilibria.gtap.welfare_decomposition` must give, for each region of a solved exercise,
the contributions of `gtapv7.tab` section 11-5: allocative (by tax), endowment,
technology (by type), population, terms of trade and investment-saving, with the EV of
`regional_ev` and the residual between the two. The contributions must not be adjusted to
sum to the EV. Pyomo and JAX runs must give the same numbers. A run it cannot split (a
Johansen run, `capFixDp`, a path that did not watch the run to its end) must raise an
error that says why.

- WHEN a recorded GEMPACK run is solved in the four steps of `replicate`, THEN every cell
  of the headers `A`, `A2` and `C1` of its `decomp.har` is matched within 4e-5 of the
  region's income.

### Requirement: The shock's steps follow GEMPACK's path
Source: change welfare-decomposition

`gtap_static(shock_steps=...)` must move each shocked cell on a straight line in levels
from its value in `check` to its value in `shock`, and shoot `"shock step"` with its
share to the run's camera after each solved step.

# Deltas: fixed-investment-shares

## ADDED Requirements

### Requirement: Investment can keep fixed regional shares
Source: change fixed-investment-shares, MAR-403

Under `savf_flag="capShrFix"`, on Pyomo and on JAX, each region's net investment must stay
at its benchmark share of world net investment, as in GEMPACK with `RORDELTA = 0`. The
solution must not depend on the residual region.

- WHEN a recorded GEMPACK run of `RORDELTA = 0` is solved in four steps, THEN every cell of
  the headers `A`, `A2` and `C1` of its `decomp.har` is matched within 4e-5 of the
  region's income.
- WHEN the world's net investment is zero in the data, THEN it raises an error.

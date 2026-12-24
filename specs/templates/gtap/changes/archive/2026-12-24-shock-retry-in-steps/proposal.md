# GTAP v7 on JAX: a shock Newton does not reach is tried in two steps

## Why

Since #376 the import price row is divided by `pmt**(1-sigma)`, so that PATH cannot accept a
wrong price. With gas (sigma 34.4) that row is steep, and Newton stalls on the GTAP 10A 40x10
with tariffs up 10 %: 300 iterations, residual 1.7e-4. The row before #376 solved it.

## What changes

- `once_then_in_steps`, the shock's default strategy: one solve and, on family, if it does
  not converge, the same shock in the steps 0.5 and 1.0, with a warning.
- The equations do not change. Other forms of the row were measured on the 40x10. Taking it
  to the power 10 solves on JAX in one go, but PATH was stopped at 30 minutes, with
  evaluation errors, where the row of #376 takes 4.4. The logarithm, `pmt == ...`, and the
  divided row at a smaller power stall on JAX too.

- A longer first step of the trust region (`EQUILIBRIA_GTAP_TR_DELTA0`) was measured too:
  30 and 100 solve the 40x10 in one go; 1, 3, 5 and 10 do not within 60 iterations. Too
  close to the limit to be the fix.

Not here: more than two steps. Tariffs up 20 % on the 40x10 did not solve in two.

## Issues

MAR-371.

## Impact (areas, ADRs)

`templates/gtap`. No ADR. A shock that has no solution now takes up to three times as long
to fail on JAX.

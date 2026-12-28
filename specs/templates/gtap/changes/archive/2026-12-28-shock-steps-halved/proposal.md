# GTAP v7 on JAX: a step Newton does not reach is halved

## Why

On GTAP 10A aggregated to 3x3 with Uruguay on its own and tariffs up 10 %, Newton stalls on
gas (elasticity 34.4) near the full shock. GAMS solves it and JAX did not: neither in one go,
nor in the steps 0.5 and 1.0, nor in four steps of a quarter. Its activity of 26 dollars is not
the cause: without it Newton stalls at the same steps.

## What changes

- After a failed solve in one go, the shock goes in steps of 0.5; a step that fails is halved
  from the last point solved, down to 0.0625. The length does not grow back.
- The 3x3 above takes 0.5, 0.75, 0.875 and 1.0, in 26 seconds.
- A shock that solves in one go, or in two steps, takes the same solves as before.
- The requirement "A shock Newton does not reach is tried in two steps" is replaced.

## Issues

MAR-370, MAR-371.

## Impact (areas, ADRs)

`templates/gtap`. No ADR. A shock that has no solution takes longer to fail on JAX.

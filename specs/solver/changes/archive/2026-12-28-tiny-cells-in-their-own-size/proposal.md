# JAX does not call a wrong value of a tiny cell solved

## Why

One dollar is 1e-12 in the model's units and the solver's tolerance is absolute, so any value
of an export of 6 dollars passes it. On GTAP 10A 3x3 with Uruguay on its own and tariffs up
10 %, JAX said "optimal" with that export at -791 %, where GAMS gives -95.09 %. Real GDP
agreed within 2e-5 points.

## What changes

- After a solve, each row is measured in its own size. Above 1e-3, Newton goes on from that
  point with the cells under 1 in units of their starting level.
- If a row stays above 1e-3 the period ends with code 2 and a warning names the row.
- No equation and no tolerance of the first solve changes. Scaling everything from the start
  was tried and stalls Newton.

With it the 3x3 is within 0.024 points of GAMS in every trade flow but one, of 0.0001
dollars, which GAMS returns as zero.

The limit: a wrong value was off by 1e-2 or more. A foreign saving near zero under capFlex is
off by 4e-6 at a good point; at a limit of 1e-6 it set off a second solve that moved the
results by about 1e-6 of their size, away from Pyomo.

One recorded run in the tests had this error: on `gtap7_3x3`, an import of 22 dollars did not
move under a tariff of 5 %. It now falls by its elasticity.

Not covered: Pyomo with PATH.

## Issues

MAR-370.

## Impact (areas, ADRs)

`solver`. No ADR. One more Jacobian per solve.

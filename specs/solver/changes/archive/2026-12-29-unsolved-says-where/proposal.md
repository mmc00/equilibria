# A GTAP period that does not solve stops sooner and says where

## Why

GTAP 10A 20x76 with tariffs up 10 % took 84 minutes to end with "code 2" and nothing else. Most
of it was Newton at the same residual until its 300 iterations, five times. The cause took a day
to find: under `capFlex` some countries that live on foreign saving (Nepal, Kyrgyzstan,
Tajikistan) do not reach the full tariff. With `capFix` the same data solve in 13 minutes.

## What changes

- A solve stops after 60 iterations in which the residual did not fall by a tenth. In the logs
  of 81 solves that converged the longest pause was 35 to 39 iterations. Nothing changes for a
  solve that converges.
- The last Newton step says where the trouble is. Near a singular point it is the direction the
  system cannot settle: on the three countries alone its angle with the singular vector is under
  25 degrees, and under 4 in five of the six points looked at.
- The period's result, the warning, `check_run` and the error of `results()` give the place and
  what to try. The advice depends on the place and on the closure.

It says where, not why: on Nepal the curve of solutions was followed and turns back at 89 % of
the tariff; on the other two it was not followed.

Not covered: Pyomo with PATH, and the other models on JAX.

## Issues

MAR-370.

## Impact (areas, ADRs)

`solver`, `blocks` (the driver asks the model), `templates/gtap`. No ADR.

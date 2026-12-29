## ADDED Requirements

### Requirement: A JAX solve that no longer gets closer stops
Source: change unsolved-says-where, MAR-370

On the family backend a GTAP Newton solve must stop after 60 iterations in which the largest
residual did not fall by a tenth, and end with code 2. A solve that converges must give the
same point, bit for bit, as without this rule.

- WHEN the system has no solution THEN the solve ends before its 300 iterations.
- WHEN a solve converges with shorter pauses THEN its iterations and its point do not change.

### Requirement: A period that does not solve says where and what to try
Source: change unsolved-says-where, MAR-370

When a GTAP period does not solve on the family backend, the run must warn, log, and leave in
`codes[period]["why"]`: how much of the shock was solved, when it went in steps; whether the
last Newton step points at the whole economy of a country, at one commodity, or at nothing
clear; the unknowns stopped at their lower bound; and the equation furthest from holding.
`equilibria.doctor.check_run` and the error of `results()` must give the same text. It must not
call the place a proven cause.

- WHEN every cell of a country moves far more than those of the others and foreign saving is
  free (`capFlex`) THEN the text names the country and offers `capFix` as another assumption.
- WHEN the closure is already `capFix` THEN `capFix` is not offered.
- WHEN one commodity moves alone and its smallest producer sells less than 1 million dollars
  THEN the text names it and offers `drop_below`.
- WHEN every cell moves alike THEN the text says that the place is not known.

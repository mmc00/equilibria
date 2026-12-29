## ADDED Requirements

### Requirement: The JAX backend holds a tiny cell to its own size
Source: change tiny-cells-in-their-own-size, MAR-370

A period solved on the family backend must be reported as solved only when every row is
below 1e-3 in its own size: the residual over the largest term of the row at the start of
the solve, with each cell under 1 measured in units of its starting level (1e-12, one
dollar, at least). A point that passes the absolute tolerance and not this one must be
solved further with the cells in those units. If a row is still above the limit, the period
must end with code 2 and a warning that names the row.

- WHEN an export of 6 dollars is left at a negative value THEN the solve goes on, or the
  period is not reported as solved.
- WHEN every row is below the limit THEN there is no second solve and the point is the one
  Newton gave, bit for bit.

## ADDED Requirements

### Requirement: PATH sees an error in a tiny variable
Source: decision of 2026-12-24

The scaled model given to PATH must measure a CDE share factor (`zcons`) whose starting
level is below 1e-6 in units of that level, and divide each row it enters by the row's
largest entry in those units, so that a wrong value of it is a residual above PATH's
tolerance. Every other column factor must be the variable's largest Jacobian entry.

- WHEN half the goods of a region have a SUBPAR of 1e-8 THEN the shock on Pyomo gives the
  same demand as with 1e-4, within 1e-3.
- WHEN no `zcons` is below 1e-6 THEN no row or column factor is above 1e6.

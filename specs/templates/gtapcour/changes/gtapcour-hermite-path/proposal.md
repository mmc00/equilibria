# GTAPCOUR's shock path as a Hermite path on the family backend

## Why

GEMPACK's reports along the shock (the Divisia indices and the `(linear,change)`
welfare decomposition) depend on the path, so the family backend walks the shock
in K and 2K steps and combines them by Richardson. A large shock needs many steps:
the private case of change gtapcour-private-data walks 32/64 (96 solves, about
30 minutes), and a single jump does not converge at all. The model variables do
not depend on the path; only the reports do, and they are integrals of smooth
curves. A few solved points with their derivatives describe those curves as well
as 96 solves.

## What changes

- On the family backend a GTAPCOUR run walks the shock in N nodes (8 by default)
  instead of two Richardson paths.
- Each node starts from a quadratic extrapolation of the three nodes before it,
  and the solver measures its row sizes once, at the first solve.
- The derivative along the path at each node comes from the nodes themselves
  (five-point differences), with no extra solve.
- The path between nodes is filled by cubic Hermite interpolation (in logs for
  positive arrays); the in-solve Divisia levels are integrated again on it, and
  every report is computed on the filled path and combined by Romberg.
- Pyomo keeps the Richardson paths.

## Issues

MAR-290.

## Impact (areas, ADRs)

`templates/gtapcour`; `templates/gtap6` (the shared path machinery: a step, a
solver option, the Hermite module). Relies on ADR-0003 (the shock lives in the
shock block), ADR-0006 (blocks do not know periods: the path lives in the recipe
and the reports), ADR-0008 and ADR-0011. Creates no ADR.

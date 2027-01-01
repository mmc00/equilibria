# Design

GAMS writes one production tree with a last index `v`. Python writes the tree with no `v`, and with
old and new capital a second one: `xfac` is GAMS's `xfac(.., "Old")` and `xfacNew` is
`xfac(.., "New")`. `vintages.split` renames the cells when a run is read, so the rest of the template
reads both cases alike, and a model with one capital is the same as before, row by row.

- **The shares of the old tree.** They move each year, so they cannot be parameters of the rows.
  `alphaUpdate(node, activity)` is a fixed variable that multiplies the share of the base year; one cell
  per node is enough because no node has two parents whose shares move, which `CESTree` checks.
  A GDX keeps only the last year's shares, so those of the base year are computed from its levels.
- **Idle capital.** GAMS writes `rrat <= demand / oldCap` with `rrat <= 1` as a complementarity. Here it is
  `rrat = ncpVUpow(demand / oldCap, 1, 1e-7)`, the function GAMS's own CNS form uses, on the ratio of the
  MCP form. With the small constants of the CNS form the new capital of an activity that shrinks ended
  at -4e-8 in the place of 0.
- **Tolerance.** `manage_vintages.yaml` has the variables of the new capital at the usual tolerance. Only
  `xfacNew` has a higher floor, 2e-5: the solvers leave up to 1.7e-11 where it is 0. `pxfacIndNew` is not
  compared in the three nests where GAMS has no row for it.
- **The reference.** IPOPT at 1e-9, not 1e-10: NLPEC's rows stop at 1.2e-10 where new capital is 0. At
  1e-8 the outputs are the same to 2e-9. The policy
  starts 2015, before the shock, from the baseline's solution: from 2014's levels GAMS does not solve it.

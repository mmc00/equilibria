# One parent for the balancing methods

## Why

Five loops did the same thing in two modules, each with its own arguments, and none of them
took a SAM or a MIP: the caller had to work out the totals. Two had the name GRAS and used
different formulas.

## What changes

- `sam_tools/balancing_methods.py`: `Balancer` and its five methods.
- `Sam`, `SAM` and `MIPData` get `balance_with`, which knows the totals of each table.
- The functions that were there call the classes. Compared with the code before, in 60
  random matrices per function: 2e-14 or less apart when they converge, with the same number
  of passes. `gras_balance` differs in the cases that do not converge, where rounding grows
  from pass to pass; both versions say they did not converge.

- Every class has its origin and what it was compared with. GRAS gives two published examples,
  and an optimiser gives the same matrix from its target function. The table in Oosterhaven
  and Talsma (2005) is another one: it is the first form of the method, without the `- 1`.

Not here: the cross entropy of Robinson, Cattaneo and El-Said (2001). The option `entropy`
cited it and is another method, as `balance_mip_entropy` says now. The MIP functions keep `SignedRAS`, and the step `mip_balance_*` of
`run_mip_to_sam` still only records the method that was asked for.

## Issues

MAR-330.

## Impact (areas, ADRs)

`data`. ADR-0015.

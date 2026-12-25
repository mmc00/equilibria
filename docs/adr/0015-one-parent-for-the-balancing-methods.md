---
status: accepted
date: 2026-12-25
---

# Every balancing method has one parent, and balances a SAM or a MIP

A method that balances a matrix (RAS, GRAS, IPFP) is a class whose parent is
`Balancer`, in `src/equilibria/sam_tools/balancing_methods.py`. The parent does the passes,
the stopping rule and the result; a method says only how it finds the factor of a row and
how it applies it. All of them are used in one way: `GRAS().balance(sam)`,
`GRAS().balance(mip)`.

The table knows which totals it must meet, and the method how to reach them. So `Sam`, `SAM`
and `MIPData` have a `balance_with(method)`, which `balance` calls: the accounts of a SAM end
with the average of what they receive and pay, and in a MIP the production, the imports and
the value added stay. A new method works on every table, and a new table with every method.
The table that is given is not changed, and a result that does not balance is an error.

There were five loops for the same idea, in two modules, and two of them had the name GRAS
with different formulas. Only one is the published one (Junius and Oosterhaven, 2003). The
other is now called `SignedRAS`, which is what it does.

Each class says where its method comes from and what it was compared with. That is how a second
wrong name was found: the option `entropy` cited the cross entropy of Robinson, Cattaneo and
El-Said (2001), which works on the column coefficients, and it is RAS on the flows with the
empty cells filled. Its class is `FilledRAS`.

## Considered Options

- **A parent that knows the SAM and the MIP** (`isinstance` in `balance`). Rejected: a new
  table would mean a change in the parent, and `sam_tools` and `babel` would import each other.
- **Remove the functions** (`gras_balance`, `balance_mip_ras`, ...). Rejected: they are
  public. They call the classes now and give the same numbers.
- **Make the MIP functions use the published GRAS.** Not here: it changes their results.

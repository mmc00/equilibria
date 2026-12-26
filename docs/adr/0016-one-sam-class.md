---
status: accepted
date: 2026-12-26
---

# One SAM class, with accounts of one or more labels

`SAM`, in `src/equilibria/babel/sam.py`, is the only class for a social accounting matrix.
Every reader returns it and every step takes it. An account is a name (`"farm"`) or a
category and a name (`("J", "agr")`); the matrix is square and has the same accounts, in the
same order, in the rows and the columns. A class for one format (`IEEMRawSAM`, `MIPRawSAM`)
is a child of `SAM` that adds how that format is read.

There were three: `SAM` with plain names, `Sam` with a category and a name, and `SAM4D` with
the cells as GAMS has them. A SAM read with one could not be given to a function that asked
for another, and `SAM` and `Sam` differed in two letters. What was different is now a view of
the same matrix: `data`, `matrix`, `records`.

The name follows PEP 8: an acronym in a class name is in capitals, as in `GRAS` and
`MIPData`. The other names were removed with no alias and no warning, because this is the last
version before 1.0.0, and an alias in 1.0.0 would have to stay.

## Considered Options

- **Aliases with a deprecation warning.** Rejected: three names for one thing is the problem.
- **Always two labels, with an empty category.** Rejected: `sam.data.loc["farm", "home"]`
  stops working for a SAM that has no categories.
- **Join the labels in one name (`"J_agr"`).** Rejected: a name can have the separator, and a
  good and a sector with the same name are the reason for the category.

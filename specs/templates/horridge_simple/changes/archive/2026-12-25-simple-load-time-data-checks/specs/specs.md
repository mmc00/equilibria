## ADDED Requirements

### Requirement: A SIMPLE base with wrong data does not load
Source: MAR-330, change simple-load-time-data-checks

`load_simple` must raise one `ValueError` that names the file and what is wrong in it: when
the header SEC, USE, FACT or SIG is missing; when a sector is repeated or the labels are not
the ones of the model, in its order; when a value is negative or not a number; when a sector
has no costs; when an import is exported; and when the costs and the domestic sales of a
sector differ by 0.001 or more, the assertion of `simple.tab`.

- WHEN one of the three bases is loaded THEN it passes.
- WHEN one cell of USE or FACT is wrong THEN the load fails and names the sector, with its
  costs, its sales and the gap.
- WHEN a wrong elasticity is a number and is not negative THEN it loads: there is nothing to
  compare it with.

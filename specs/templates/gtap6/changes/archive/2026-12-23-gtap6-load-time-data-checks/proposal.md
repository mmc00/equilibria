# GTAP 6: a wrong base does not load

## Why

The loader takes cells by position. A base that does not balance or has its regions in
another order loaded without a word, and a missing header was a bare `KeyError`.

## What changes

- `babel/har/checks.py` holds what does not depend on the model (presence, size, labels,
  sign, balances with their tolerance), taken from GTAP v7's checks, which now use it.
- `templates/gtap6/data_checks.py` says which headers and which identities GTAP 6 has.
- The tolerance is GTAP v7's, measured again on 19 bases and 83 updated bases of GTAP 6 and
  GTAPCOUR: the worst gap above 1,000 dollars is 2.4e-5 of its account; the limit is 1e-4.
- GTAP v7 accepts a negative `SUBP`: a CDE substitution parameter may be one.

Not here: the GDX route of GTAP v7 and the other seven formats of MAR-330.

## Issues

MAR-330 (format 8 of 10).

## Impact (areas, ADRs)

`templates/gtap6`, `templates/gtap` and the HAR reader's folder. No ADR.

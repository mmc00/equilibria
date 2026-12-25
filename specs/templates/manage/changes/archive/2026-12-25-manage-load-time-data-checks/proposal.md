# MANAGE: a base with wrong data does not load

## Why

MANAGE reads the levels GAMS calibrated, and nobody looked at them: a SAM out of balance, or a
level changed by hand, loaded without a word.

## What changes

- `templates/manage/data_checks.py`: the symbols, accounts and signs of the SAM in the GDX,
  its balance, and the comparison of the 2014 levels with it. `load_bau` calls it.
- `babel/sam_checks.py`: an account may be one label, as in MANAGE, and not only a category
  and an element.
- The limit of the balance is the one of PEP and the GTAP bases, 1e-4 of the account; Ghana's
  SAM balances to 2e-12. The limit of the levels is 1e-6; they agree to 1e-12.

Not here: output by good and exports, which are in physical units for some goods; the Excel
MIP, IEEM, SIMPLE and the GDX route of GTAP v7.

## Issues

MAR-330.

## Impact (areas, ADRs)

`templates/manage`. No ADR.

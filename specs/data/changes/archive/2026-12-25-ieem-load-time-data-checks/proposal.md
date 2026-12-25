# IEEM: a raw workbook with wrong cells does not load, and balancing balances

## Why

The reader took text as zero and trusted the position of rows and columns, so a workbook with
another order put the numbers in other accounts. And `balance_ras`, the step after it, broke a
good SAM. The one of Costa Rica for 2016 balances to 3e-14 and has 46 negative cells (falls in
stocks). Its gap of 3e-7, rounding, is above the absolute tolerance of 1e-9, so RAS ran, and
with negative cells it does not converge: investment ended 134,017 million colones off, 2.4 %.

## What changes

- `sam_tools/ieem_raw_excel.py`: the checks of the sheet. A gap warns and does not stop, because
  the workbook is raw and a later step balances it.
- `sam_tools/balancing.py`: rounding is not a gap, and GRAS for negative cells. The SAM of Costa
  Rica is left as it is; with random errors of 0.1 to 5 % in every cell, and its accounts
  aggregated to 32 or 87, it is balanced again with every sign kept.
- `sam_tools/checks.py`: the balance of a table, and the error when a step did not reach it.

Not here:

- `gras_balance`, used for the MIP, has the name of the method but multiplies the negative
  cells by the factors where the paper divides them. Results depend on it, so it is a change
  of its own (it is named `SignedRAS` since `one-parent-for-balancing-methods`).
- The steps of `run_ieem_to_pep` after the balance lose it again (the change in stocks is
  dropped, among others). It warns now; PEP already refuses such a SAM.

## Issues

MAR-330.

## Impact (areas, ADRs)

`data`. No ADR.

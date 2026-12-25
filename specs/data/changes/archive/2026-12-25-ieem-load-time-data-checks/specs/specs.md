## ADDED Requirements

### Requirement: A raw IEEM workbook with wrong cells does not load
Source: MAR-330, change ieem-load-time-data-checks

`IEEMRawSAM.from_ieem_excel` must raise a `ValueError` when a cell of the matrix has text or a
value that is not a number; when the names of the columns, if the sheet has them, are not the
ones of the rows in the same order; when a group has an empty row or a total between its
accounts; and when an account appears twice in a group. When an account does not balance by
more than 0.01 % it must load and warn, with the name of the account, both totals and the gap.

- WHEN an activity and a commodity share a name THEN both are kept.
- WHEN a cell is empty THEN it is zero.
- WHEN a cell is negative THEN it loads: a fall in stocks is negative.

### Requirement: Balancing a SAM leaves it balanced
Source: MAR-330, change ieem-load-time-data-checks

`balance_ras` must not change a SAM whose gaps are of rounding size (1e-12 of the largest
account). It must keep the sign of every cell and, with negative cells, use GRAS (Junius and
Oosterhaven, 2003). `balance_sam_ras`, `Sam.balance_ras` and `run_manual_pipeline` must raise a
`ValueError` that names the accounts when one still does not balance by more than 0.01 %.
`run_ieem_to_pep` must warn when the SAM it returns does not balance.

- WHEN a SAM has no negative cell THEN the result is the one of RAS.

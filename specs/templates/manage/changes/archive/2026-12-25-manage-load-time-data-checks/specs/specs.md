## ADDED Requirements

### Requirement: A MANAGE base with wrong data does not load
Source: MAR-330, change manage-load-time-data-checks

`load_bau`, which every way of loading MANAGE goes through, must raise one `ValueError` that
names the file and what is wrong in it: when the GDX lacks a symbol the checks read; when the
SAM is empty, has a cell that is not a number or an account outside the set `is`; when a sale,
a purchase, a payment to a factor, an import or an export is negative; when the row and column
totals of an account differ by more than 0.01 % of the account; when a 2014 level is not a
number; and when a 2014 level differs from the flow of the SAM it was calibrated from by more
than one millionth.

- WHEN Ghana's baseline or one of its five shock runs is loaded THEN it passes.
- WHEN one cell of the SAM is 1 % off THEN the load fails and names its two accounts and the
  cell.
- WHEN the level of a purchase, a factor payment, an import, an income, saving or a debt is
  0.01 % off THEN the load fails and names it, with both numbers.
- WHEN an elasticity is infinite THEN it loads: it is GAMS's perfect substitution.
- WHEN output by good or an export is wrong THEN it loads: some goods are in physical units
  and are not compared.

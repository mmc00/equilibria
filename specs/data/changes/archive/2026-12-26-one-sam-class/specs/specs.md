# Deltas: one SAM class

## ADDED Requirements

### Requirement: There is one SAM class
Source: MAR-268, ADR-0016, change one-sam-class

`load_sam_4d`, `load_pep_sam`, `parse_sam`, `run_mip_to_sam` and `run_ieem_to_pep` must return
a `SAM` or a child of it. Its accounts must be names, or tuples with a category and a name. It
must have the same accounts, in the order of the rows, in the rows and the columns, and must
raise a `ValueError` when an account is repeated or is only on one side. It must not change
the table it was made from.

- WHEN the accounts are names THEN `sam.data.loc["farm", "home"]` is a cell.
- WHEN a good and a sector share a name THEN their category tells them apart.
- WHEN a SAM is written to GDX and read back THEN each cell has the same value.

## MODIFIED Requirements

### Requirement: Balancing a SAM leaves it balanced
Source: MAR-330, change ieem-load-time-data-checks

`balance_ras` must not change a SAM whose gaps are of rounding size (1e-12 of the largest
account). It must keep the sign of every cell and, with negative cells, use GRAS (Junius and
Oosterhaven, 2003). `balance_sam_ras`, `SAM.balance_ras` and `run_manual_pipeline` must raise a
`ValueError` that names the accounts when one still does not balance by more than 0.01 %.
`run_ieem_to_pep` must warn when the SAM it returns does not balance.

- WHEN a SAM has no negative cell THEN the result is the one of RAS.

### Requirement: Every balancing method has one parent and balances a SAM or a MIP
Source: ADR-0015, change one-parent-for-balancing-methods

RAS, GRAS, `SignedRAS`, `FilledRAS` and IPFP must be subclasses of `Balancer`, which has the
passes, the stopping rule and the result. `method.balance(table)` must accept a `SAM` or a
`MIPData` and return a balanced copy with the name of the method, the iterations and the
gap before and after. It must not change `table`, and must raise a `ValueError` that names the
accounts when the result does not balance by more than 0.01 %.

- WHEN the table is a `MIPData` THEN `X`, `Z_m`, `F_m` and `VA` do not change.
- WHEN GRAS runs on the example of Temurshoev, Miller and Bouwmeester (2013) THEN it gives the
  published matrix.
- WHEN `ras_balance`, `gras_balance`, `balance_mip_*` or `ipfp_rebalance` converged before
  THEN they give the same numbers.

# Deltas: stable names

## MODIFIED Requirements

### Requirement: There is one SAM class
Source: MAR-268, ADR-0016, change one-sam-class

`load_sam_4d`, `load_pep_sam`, `parse_sam`, `mip_to_sam` and `ieem_to_pep` must return
a `SAM` or a child of it. Its accounts must be names, or tuples with a category and a name. It
must have the same accounts, in the order of the rows, in the rows and the columns, and must
raise a `ValueError` when an account is repeated or is only on one side. It must not change
the table it was made from.

- WHEN the accounts are names THEN `sam.data.loc["farm", "home"]` is a cell.
- WHEN a good and a sector share a name THEN their category tells them apart.
- WHEN a SAM is written to GDX and read back THEN each cell has the same value.

### Requirement: Balancing a SAM leaves it balanced
Source: MAR-330, change ieem-load-time-data-checks

`balance_ras` must not change a SAM whose gaps are of rounding size (1e-12 of the largest
account). It must keep the sign of every cell and, with negative cells, use GRAS (Junius and
Oosterhaven, 2003). `balance_sam_ras`, `SAM.balance_ras` and `run_manual_pipeline` must raise a
`ValueError` that names the accounts when one still does not balance by more than 0.01 %.
`ieem_to_pep` must warn when the SAM it returns does not balance.

- WHEN a SAM has no negative cell THEN the result is the one of RAS.

### Requirement: The balancing method of a MIP is the one that is asked for
Source: MAR-330, change mip-load-time-data-checks

`mip_to_sam` must balance the MIP with `balancing_method` before it becomes a SAM, and leave
the cost of each industry, the value added and the imports as they are. It must raise a
`ValueError` when the method does not reach a balance, changes the sign of a final demand, or
does not exist. The final SAM must be balanced with GRAS, and it must be an error when an
account still does not balance by more than 0.01 %.

- WHEN the MIP balances THEN every method gives the SAM of `none`.
- WHEN `product_tax_rates` is given THEN it warns that it is not used.

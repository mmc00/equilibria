## ADDED Requirements

### Requirement: A MIP with wrong data does not load
Source: MAR-330, change mip-load-time-data-checks

`MIPRawSAM.from_mip_excel` and `load_mip_excel` must raise a `ValueError` when a cell has a value
that is not a number; when the industries and the products are not the same accounts in the same
order, or one is repeated; when the value added is not found; and when a value would be lost.
`MIPRawSAM.from_mip_excel` must also raise it for a final demand that is not of households,
government, investment or exports. The production of an industry must be its inputs, domestic and
imported, plus its value added. A MIP where a product or an industry is short of its production
by more than 0.01 % must load and warn, with its name.

- WHEN a cell is empty THEN it is zero.
- WHEN the sheet has a last row or column `X` or `Total` THEN it is not read as an account.

### Requirement: The balancing method of a MIP is the one that is asked for
Source: MAR-330, change mip-load-time-data-checks

`run_mip_to_sam` must balance the MIP with `balancing_method` before it becomes a SAM, and leave
the cost of each industry, the value added and the imports as they are. It must raise a
`ValueError` when the method does not reach a balance, changes the sign of a final demand, or
does not exist. The final SAM must be balanced with GRAS, and it must be an error when an
account still does not balance by more than 0.01 %.

- WHEN the MIP balances THEN every method gives the SAM of `none`.
- WHEN `product_tax_rates` is given THEN it warns that it is not used.

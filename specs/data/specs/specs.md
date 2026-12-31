# Data specification

Last synced: 2026-12-26

## Purpose

Reading and writing model data (HAR, GDX, SAM, MIP), the datasets bundled
with the package, and the record of where every reference file under `data/`
came from (ADR-0010).

## Scope

The code prefixes listed under `data` in `specs/areas.toml`, and the `data/`
folder. Model equations and solvers are out.

## Requirements

Add one block per behavior below this paragraph, in this form (the name is
the requirement's identity):

```markdown
### Requirement: <name>
Source: <issue, PR, ADR or paper that justifies it>

State the behavior in one or two sentences using "must" or "shall".
```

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

### Requirement: A SAM read from Excel keeps each cell in its account
Source: MAR-330, change pep-load-time-data-checks

`load_sam_4d` must give each value the row and column account it has in the sheet. It must
raise a `ValueError` that names the file when an account appears twice, when a cell has
text, and, unless `check=False`, when an account does not balance.

- WHEN a good and a sector share a name (`I.AGR`, `J.AGR`) THEN both are kept.
- WHEN a raw SAM is read with `check=False` THEN its gaps do not stop the load.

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
Oosterhaven, 2003). `balance_sam_ras`, `SAM.balance_ras` and `run_manual_pipeline` must raise a
`ValueError` that names the accounts when one still does not balance by more than 0.01 %.
`ieem_to_pep` must warn when the SAM it returns does not balance.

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

`mip_to_sam` must balance the MIP with `balancing_method` before it becomes a SAM, and leave
the cost of each industry, the value added and the imports as they are. It must raise a
`ValueError` when the method does not reach a balance, changes the sign of a final demand, or
does not exist. The final SAM must be balanced with GRAS, and it must be an error when an
account still does not balance by more than 0.01 %.

- WHEN the MIP balances THEN every method gives the SAM of `none`.
- WHEN `product_tax_rates` is given THEN it warns that it is not used.

### Requirement: A region's SAM comes from any GTAP database
Source: MAR-410, change sam-from-gtap

`sam_from_gtap` must return the `SAM` of one region from a HAR or a GDX file with the names of
GTAP 7 on or the classic ones, with the same accounts for all of them. It must not balance,
drop or make up a flow: what the household and the government do not spend is their saving. When
an account does not balance by more than 0.01 % it must warn with its name.

- WHEN the database is one of `data/gtap6` or `data/gtap7` THEN every region balances, and the
  saving of the household and the government is `SAVE` plus `VDEP`.
- WHEN the database is GTAP 9 of `data/manage/gams` with `land_zones=True` THEN the cells of Ghana
  and Costa Rica are the ones of `data/manage/gtap9_raw_sam`, except those its program cleaned
  and the income tax on land, which it leaves out.
- WHEN the region or a flow is not in the file THEN it is a `ValueError` that names it.

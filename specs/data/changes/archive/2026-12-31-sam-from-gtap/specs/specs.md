# Deltas: a SAM from a GTAP database

## ADDED Requirements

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

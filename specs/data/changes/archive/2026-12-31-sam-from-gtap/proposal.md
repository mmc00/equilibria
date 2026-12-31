# A SAM from a GTAP database

## Why

Every model that starts from a SAM can start from GTAP, and `sam_tools` had no way to do it.
The programs that make it belong to a model (MANAGE-WB) and to one release of GTAP.

## What changes

- `sam_from_gtap(source, region)` and `GTAPDatabase` in `equilibria.sam_tools`: the SAM of a
  region, in millions of dollars, from a HAR or a GDX file, with the names of GTAP 7 on or the
  classic ones.
- `data/manage/gtap9_raw_sam`: the SAM of Ghana and Costa Rica as MANAGE-WB first writes it,
  to compare.

What only a model needs (transfers, enterprises, debt, cleaning, balancing) is not here. For
MANAGE it is MAR-409.

## Issues

MAR-410.

## Impact (areas, ADRs)

`data`. ADR-0010, ADR-0016.

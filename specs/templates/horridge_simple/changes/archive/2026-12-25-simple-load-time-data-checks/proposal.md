# SIMPLE: a base with wrong data does not load

## Why

`simple.tab` stops when the costs and the sales of a sector differ. Ours read the same file
and did not look: only a test did, for the bases of the repository.

## What changes

- `templates/horridge_simple/data.py`: `read_simple` checks the headers, labels, signs and
  numbers with `babel/har/checks.py`, and the balance with the limit of `simple.tab`, 0.001.
  The bases are off by 0, 8e-5 and 2e-4 (the last two are in single precision).

Not here: IEEM, the Excel MIP and the GDX route of GTAP v7.

## Issues

MAR-330.

## Impact (areas, ADRs)

`templates/horridge_simple`. No ADR.

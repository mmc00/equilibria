# Tiny activities can be left out of a GTAP v7 base

## Why

GTAP 10A 40x41 with tariffs up 10 % does not solve on JAX with six activities that sell less than
100,000 dollars, and solves in one go without them. The package had an opt-in filter for small
flows (`load_from_har(filter_config=)`), but it did not balance what it left: on the 20x10 it
removed 55 million dollars of exports and moved nothing else, after the data check, so nobody
was told. It never removed an activity, and half of its options were not read.

## What changes

- `load(..., drop_below=x)` leaves out the activities that sell less than `x` million dollars and
  balances the accounts again. The data check runs on the result.
- `filter_config`, `FilterConfig` and `filter_sam` are removed. They were not among the names
  that do not change.

On the 40x41 and the 20x76, with a limit of 0.1, no flow over 1 million dollars moves more than
0.22 %. On the 3x3 with Uruguay on its own, 27 of 30 results are within 0.02 points of GAMS on
the whole data; the two that are far off are imports that competed with a dropped producer.

Not covered: a base in GDX, and small flows of activities that stay.

## Issues

MAR-370.

## Impact (areas, ADRs)

`templates/gtap`. No ADR. The default does not change.

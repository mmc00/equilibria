# A bound on the welfare decomposition of GTAP 6.2

Linear: MAR-289.

## Why

The EV and its decomposition (`EV`, `EV_ALT`, `CNT*`) were compared with GEMPACK but not
judged: a run could drift there and still count as a replication.

## What changes

`over_tolerance()` also lists every welfare variable with a cell past 1e-7 of its region's
base income, the smaller one's in a cell of two regions. No result changes.

## Measured

Worst cell 1.2e-8 (`EV(USA)`, 3x3 `prod_unemp`), on the 20 recorded runs of 3x3 and 10x7 on JAX, and 12 of them on Pyomo.

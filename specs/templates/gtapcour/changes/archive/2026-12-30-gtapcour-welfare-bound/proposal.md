# A bound on the welfare decomposition of GTAPCOUR

Linear: MAR-289.

## Why

The EV and its decomposition (`EV`, `EV_ALT`, `CNT*`) were compared with GEMPACK but not
judged: a run could drift there and still count as a replication.

## What changes

`over_tolerance()` also lists every welfare variable with a cell past 1e-6 of its region's
base income, the smaller one's in a cell of two regions. No result changes.

## Measured

Worst cell 4.6e-7 (`EV(MOR)`, 28x3 `ftneuntr`), on the 29 recorded runs of 28x3, 10x10 and 3x3 on JAX, and 13 of them on Pyomo.

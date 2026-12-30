# The welfare decomposition, on the blocks

Linear: MAR-289 (step 1 of MAR-402, `R-MONOLITH` PR 2).

## Why

The decomposition of the EV in `templates/gtap/welfare_decomp.py` did not work: the only
script that ran it built the old single-file model and ended with an error or with zeros.
Its formulas were not GEMPACK's either: the terms of trade added up quantity changes, not
price changes, and the tax effect compared the data before the shock with itself. The
old model cannot be deleted while something still needs it.

## What changes

- `equilibria.gtap.welfare_decomposition(ex, path)` gives the contributions of
  `gtapv7.tab` section 11-5 (`E_EV_ALT`) by region, the allocative effect by tax and the
  technology effect by type, on Pyomo and on JAX. `to_har` writes GEMPACK's headers.
- `WelfarePath` is a camera that keeps the solved steps of the shock. `in_steps` shoots
  a new point, `"shock step"`, after each one.
- `in_steps` moves the shocked cells on a straight line in levels, as GEMPACK's Gragg
  path does; it used to compound the change. The solution at the end is the same, but a
  sum along the path is not: in ME7B the terms of trade went from 259 to 5 US$ million
  away from GEMPACK.
- The old functions, the HAR writer and the options of `run_gtap.py` are gone.

## Measured

Four steps against GEMPACK's Gragg 8-16-32, every cell of the headers `A`, `A2` and `C1`,
as a share of regional income: at most 2.8e-5 on the 34 recorded runs of `nus333` the
door can run, and 4.2e-6 on the +10 % tariff run of 3x3, 3x4, 5x5, 10x7 and 15x10. The
other nine runs of `nus333` are refused by the door already.

## Not in this change

- The preference effect (`CNTdpar`), which only moves under `capFixDp`: refused.
- The detail by commodity and by factor of `decomp.har`.

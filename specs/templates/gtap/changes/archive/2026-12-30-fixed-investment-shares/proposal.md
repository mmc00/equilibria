# GEMPACK's fixed investment shares (RORDELTA = 0) in GTAP v7

Linear: MAR-403

## Why

GEMPACK divides world investment by one of two rules: equal movement of expected returns
(`RORDELTA = 1`, our `capFlex`) or fixed shares of world net investment (`RORDELTA = 0`).
The second had no equation here. The closure accepted its GAMS name, `capShrFix`,
but wrote the row of `chif` twice and the run ended unsolved. The five recorded GEMPACK runs of that rule were compared with
`capFix`, which fixes foreign savings: up to 2.7e-4 of income away in the welfare
decomposition.

## What changes

- `savf_flag="capShrFix"` solves `xiagg - depr * kstock = chiInv * xigbl` outside the
  residual region, with `chiInv` from the data (GAMS `model.gms:1164-1165`,
  `cal.gms:426`), on Pyomo and on JAX.
- `residual_region="auto"` is allowed under it: the shares sum to one, so the choice does
  not change the solution.
- The GEMPACK parity gate solves its `RORDELTA = 0` records with `capShrFix`. Its floors
  do not change.

`capFix` and the default, `capFlex`, do not change.

## Measured

- Welfare decomposition, +10 % on every tariff, four steps, worst cell over regional
  income: 4.2e-6 (3x3, 3x4), 3.9e-6 (5x5, 10x7) and 4.4e-6 (15x10, JAX only).
- Quantities, median distance to GEMPACK in percentage points: from 1.5e-2 to 7e-7 on
  3x3 and 5x5, and from 2.8e-2 to 2e-6 on 10x7.
- Against GAMS 53.5 under the same closure, `nus333`, four shocks (tariff, labour,
  technology, output tax): every recorded variable within 1e-4.

## Not in this change

- `capFixDp` stays not validated.

# Plan: the rest of GTAP v7 (step 3)

Spec: [`design.md`](design.md), step 3. Branches from `main` after #437.

## What a trial run gave

On 2026-12-31 (`e7455bc5`) the describer of step 1 ran on all 99 equations of the default
closure. 85 gave one formula, equal to the model in every cell. 14 did not:

| Equations | Why |
|---|---|
| `eq_kstock`, `eq_xaa_tmg`, `eq_xda`, `eq_xma`, `eq_paa`, `eq_xweq`, `eq_pmteq` | A share or elasticity loses its name (`float()`, a dictionary the rule captured) and prints as a number |
| `eq_ptmg` | Its weights come as plain numbers |
| `eq_pdeq`, `eq_pabs`, `eq_gdpmp` | The sum covers part of the agents |
| `eq_pmeq`, `eq_pmcifeq` | The importer and the exporter are the same region |
| `eq_ytax` | One equation per tax stream |

A formula that passed can still be wrong: `eq_xfteq` and `eq_xi` print `^0`, an elasticity
that lost its name because it is 0 in the data. So **a number other than 0, 1 and the 1e-12
of a division is an error**, and no exponent may be a plain 0.

## Four pull requests

1. **Supply, factors and closure** (21 equations): `gtap7:supply`, `gtap7:factors`,
   `gtap7:closure`. Names for what a rule reads through `float()` or captured at setup; the
   forms of a mobile, sluggish and specific factor and of a finite transformation between
   markets; the residual region and the capital factors as sets.
2. **Demand** (27, and `eq_rorg` in the closures that have it): `gtap7:demand`. The
   Cobb-Douglas region, the other capital accounts (`savf_flag`), `sigmag` and `sigmai`.
3. **Trade** (25): `gtap7:trade`. The sample keeps its two regions: the cells where a partner is
   the region itself are not read, and the others say which is which. Every good is a margin
   there; the part of the agents a sum covers.
4. **Income** (16) and the whole model: `gtap7:income`, `show("gtap7")`, and the page of the
   documentation beside the correspondence of MAR-294.

## Rules for each

- The blocks are not edited, so no photo or gate moves.
- Each formula equals the block's equation to 1e-9 in every cell of the sample, of `nus333`
  and of `9x10`, in every case, with `if_sub` on and off.
- Each formula, changed in one place, fails the check (`test_check_catches.py`).
- Every name is in `maps/gtap7.yaml`; each GAMS and GEMPACK name is declared in the original.
- Each formula that has an equation in Corong et al. (2017) has its coefficients in percentage
  changes (`test_gtap7_corong.py`).
- The text of the blocks already published does not change.
- The maintainer reads the page of each block before it is published.

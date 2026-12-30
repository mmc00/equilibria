# MANAGE over several years in a row

## Why

MANAGE is a recursive-dynamic model: capital, debt and population carry over from one year to the
next. The template solved one year only, and a recipe with a second one raised.

## What changes

- `manage_years(last)` solves 2014 to `last`; the one-year recipe is its first step.
- The step from one year to the next works from any year. The birth and survival rates move with
  the year, and the average interest on public debt remembers every past year.
- A new reference: GAMS's own run of Ghana's baseline to 2030, `data/manage/gha_gtap9_years`.

Not here: a shock along several years (GAMS's Simulation task, with free GDP, is MAR-269) and the
years in the public door `equilibria.manage`.

## Issues

MAR-267.

## Impact (areas, ADRs)

`templates/manage`. ADR-0006, ADR-0008, ADR-0011.

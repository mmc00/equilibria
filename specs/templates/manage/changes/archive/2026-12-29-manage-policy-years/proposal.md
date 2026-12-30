# A MANAGE policy over several years, with GDP free

## Why

MANAGE's baseline holds real GDP at its target, so no shock could move it. A policy question
("what does a higher VAT do to GDP by 2030?") needs GAMS's other task, Simulation.

## What changes

- A second closure, `ClosureConfig.simulation()`: real GDP is free and labour productivity stays
  at the baseline's level of each year.
- `policy_exercise(shock, start, last)`: a shock that starts in a year and stays.
- A new reference, `data/manage/gha_gtap9_policy_years`: GAMS's runs of a higher VAT and of more
  productive agriculture, from 2016 to 2030.

Not here: the emission target (`redGhg`), the other half of MAR-269, and the years in the public
door `equilibria.manage`.

## Issues

MAR-269.

## Impact (areas, ADRs)

`templates/manage`. ADR-0003, ADR-0008, ADR-0012.

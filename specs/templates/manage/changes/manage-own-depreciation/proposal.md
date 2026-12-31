# Your own depreciation for MANAGE

## Why

Upstream writes a depreciation of 4 % for every country, and the capital of the base year comes from it.
The rate decides how fast capital grows, and so the productivity the baseline finds and a policy uses.

A policy on a baseline with 6 % also showed that the system has a second solution in 2015, with
electronics shut down, and that a policy started from last year's levels goes there before any shock.

## What changes

- `project` takes `depreciation=`: one rate from the base year on, or rates by year and activity.
- `advance_year` reads `deprA` of each year when the data have their own rates.
- A policy or a target with `baseline=` starts from that baseline's solution in the years before the shock.
- A new reference, `data/manage/gha_gtap9_depreciation`: GAMS's baseline with 6 %, with rates by year,
  and the VAT policy on the 6 % baseline.

GAMS's usual run of that policy ends at the second solution in 2015, so `run_policy.sh` changes how it
is solved, not the model: 2015 without IPOPT's row scaling, and the VAT of 2016 in 20 steps.

## Issues

MAR-407.

## Impact (areas, ADRs)

`templates/manage`, the door. ADR-0010, ADR-0011.

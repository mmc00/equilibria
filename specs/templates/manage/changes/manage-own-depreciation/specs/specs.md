# Delta: templates/manage

## ADDED Requirements

### Requirement: Depreciation can be the user's
Source: MAR-407, change manage-own-depreciation, `data/manage/gams/gtapSamV6.gms`, `inc/cal/inical.inc`

`project(data, depreciation=...)` takes a rate from the base year on, or rates by year and activity.

- WHEN it is one rate THEN the capital of 2014 is GTAP's depreciation over it, the returns of 2014
  follow, and the activities keep their proportions.
- WHEN it is by year THEN the capital of 2014 stays and a year not named keeps its own rate.
- WHEN GAMS runs with the same rates THEN every cell of every year to 2030 matches, against
  `data/manage/gha_gtap9_depreciation`.
- WHEN a shock moves `deprA` and the data have rates by year THEN it is an error: the shock would last
  one year only.

### Requirement: A policy starts from its baseline's solution
Source: MAR-407, change manage-own-depreciation

- WHEN `policy_exercise` or `target_exercise` has `baseline=` THEN every year before the shock
  starts from the baseline's solution of that year, so it is the baseline's.
- WHEN the VAT goes up on the baseline with 6 % of depreciation THEN every cell to 2030 matches GAMS
  (`data/manage/gha_gtap9_depreciation`).

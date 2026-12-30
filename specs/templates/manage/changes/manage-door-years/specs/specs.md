# Delta: templates/manage

## ADDED Requirements

### Requirement: The door goes to the last year of the data
Source: MAR-368, change manage-door-years, ADR-0012

A run of several years must need `equilibria.manage` only: `load("gha_gtap9_years")`, which ships in
the wheel, `manage_years`, `policy_exercise` and `target_exercise`.

- WHEN a run has several years THEN `results(ex)` has a column per year, and `pct` is the change from
  2014 to the last one.
- WHEN a quantity or a price changes sign from any year to the next THEN `results` logs a WARNING that
  names both years.
- WHEN `results(policy).against(results(baseline))` is asked THEN it is the percent gap of each year;
  runs with other cells are an error.
- WHEN `replicate` runs `baseline_2030`, `vat_up_2016`, `agri_labour_2016` or `ghg_target_10` THEN
  every cell of every year is within the tolerance of the one-year run, except `interest` in 2017,
  loose in GAMS's own row.
- WHEN a shock given to `policy_exercise` reaches no cell, or names a variable the run does not have,
  THEN it is an error before anything is built.

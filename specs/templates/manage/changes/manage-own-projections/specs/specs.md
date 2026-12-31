# Delta: templates/manage

## ADDED Requirements

### Requirement: GDP and population can be the user's
Source: MAR-405, change manage-own-projections, `data/manage/gams/inc/cal/inical.inc`

`project(data, gdp_growth, population_growth)` replaces the growth of the years it names, and works
out again everything GAMS derives from the two paths.

- WHEN GAMS runs on the same paths THEN every cell of every year to 2030 matches, in the baseline and
  in a policy on it, against `data/manage/gha_gtap9_projections`.
- WHEN a year or an age group is not named THEN it keeps its own growth rate.
- WHEN a policy or an emission target is asked on projected data THEN it needs `baseline=`, a run
  `manage_years` exercise on the same data that reaches the last year; without it, or with a baseline
  of other data, it is an error before anything is built.
- WHEN a year is not one the data solve, an age group does not exist, or a rate is not a number above
  -100 THEN it is an error that says which.

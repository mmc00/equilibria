# Delta: templates/manage

## ADDED Requirements

### Requirement: Another country with the same code
Source: MAR-266, change manage-costa-rica

- WHEN `load("cri_gtap9")` is solved from 2015 to 2030 on the family backend THEN every cell matches
  GAMS (`data/manage/cri_gtap9`).
- WHEN a file or folder of another region is given THEN `load` takes its `<REGION>_BaU.gdx`.
- WHEN a folder has none, or several, THEN it is an error that says so.

### Requirement: A year across the borrowing kink is reached from the baseline
Source: MAR-266, change manage-costa-rica, `data/manage/gams/inc/model.inc` (`e_interest`)

- WHEN the walk from last year's solution does not reach a year of a policy with `baseline=` on the
  family backend THEN the walk starts from the baseline's solution of that year.
- WHEN Costa Rica's VAT goes up in 2016 THEN 2020, when the government borrows again, matches GAMS but
  for `totTr(w-ww_world)`, which no row reads.

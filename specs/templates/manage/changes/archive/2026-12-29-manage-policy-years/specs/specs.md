## ADDED Requirements

### Requirement: A policy over several years moves real GDP
Source: MAR-269, change manage-policy-years, `data/manage/gams/inc/model_def.inc`, `inc/cal/inical.inc`

The closure `simulation` is GAMS's task Simulation: `rgdpmp` free and `chixFacL`, the labour
productivity, fixed at the level the baseline found for each year (`MANAGEData.productivity`).
It must differ from the baseline closure in that pair only.

`shocks.policy_exercise(shock, start, last)` must solve the years before `start` as the baseline,
apply the shock in `start` and keep it in every later year.

- WHEN `vat_up` or `agri_labour` starts in 2016 THEN every cell of every year matches GAMS's run
  in `data/manage/gha_gtap9_policy_years` at the tolerance of the one-year run.
- WHEN there is no public borrowing THEN `interest` is not negative: its rows read the fourth power
  of the rate, so they hold at both signs. GAMS sets no bound and ends on the positive side.
- WHEN the shock is on a variable that takes the baseline's level every year (`chixFacL`,
  `brateU`, `drate`) THEN it is an error, since it would last one year.
- WHEN `start` is not between 2015 and `last` THEN it is an error.

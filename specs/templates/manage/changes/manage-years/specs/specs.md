## ADDED Requirements

### Requirement: MANAGE solves several years in a row
Source: MAR-267, change manage-years, `data/manage/gams/inc/solve/iterloop.inc`, `resLastYear.inc`

`recipe.manage_years(last)` must calibrate 2014 and solve every year from 2015 to `last`, each
from the year before it: the exogenous cells and the lags moved to the year, then the start point
of GAMS's `resLastYear.inc`, whose price factor needs the year before last from 2016 on.
`manage_one_year()` is `manage_years(2015)`. The years come from the data (`MANAGEData.years`, the
GDX's set `tt`), and the closure is the fixed cells of the last one: GAMS also fixes the stocks of
the years it already solved.

The birth and survival rates must take each year's own value. The average interest on the debt
(`e_avgDebtInt`) must weigh the debt issued in every past year.

- WHEN MANAGE runs to 2017 THEN every cell of each year matches the reference
  `reference("gha_gtap9_years", "gams", form="mcp", task="baseline", year=2030, mcp_solver="nlpec-ipopt")`
  at the tolerance of the one-year run, except `interest` in 2017, within 2e-5: GAMS's own row is
  loose there.
- WHEN `MANAGE_LAST_YEAR=2030` is set THEN the same test runs and compares every year to 2030.
- WHEN a recipe skips a year, or asks for a year the data do not have, THEN it is an error that
  names the year.

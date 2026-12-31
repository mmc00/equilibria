# Your own path of GDP and population for MANAGE

## Why

The baseline takes GDP and population from the World Bank and the United Nations as GAMS wrote them.
There was no way to use another projection. Changing the parameters by hand leaves the birth and
survival rates, the growth per head and the GDP target on the old path, and a policy would use the
productivity of the old baseline: no error, a wrong answer.

## What changes

- `equilibria.manage.project` takes growth in percent by year, and by age group for population.
- `policy_exercise` and `target_exercise` take `baseline=`; projected data need it.
- A new reference, `data/manage/gha_gtap9_projections`: GAMS's baseline on other paths and a higher
  VAT on that baseline.

## Issues

MAR-405.

## Impact (areas, ADRs)

`templates/manage`, the door. ADR-0010, ADR-0012.

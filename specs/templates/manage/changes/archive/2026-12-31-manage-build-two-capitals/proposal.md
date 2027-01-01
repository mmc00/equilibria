# Old and new capital for any region of GTAP 9

## Why

`load("gha_gtap9_vintages")` has old and new capital for Ghana only. Another country needed a GAMS run
of MANAGE-WB with `vintages` on.

## What changes

- `build_country(region, vintages=True)`: the elasticities and shares of each capital, the stay of the old
  one (`p_invElas`), and no nest that shares capital out between activities.
- A new reference, `data/manage/col_gtap9_vintages`: GAMS for Colombia, baseline to 2019.

## Issues

MAR-434.

## Impact (areas, ADRs)

`templates/manage`. ADR-0009, ADR-0013.

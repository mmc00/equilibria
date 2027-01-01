# Delta: templates/manage

## ADDED Requirements

### Requirement: A country made with no GAMS can have old and new capital
Source: MAR-434, change manage-build-two-capitals, `data/manage/gams/inc/Base.inc`, `inc/cal/inical.inc`

- WHEN `build_country(region, vintages=True)` is called THEN each capital has its elasticities and shares,
  and the calibration from GAMS's SAM of Colombia is GAMS's (`data/manage/col_gtap9_vintages`).
- WHEN Colombia is solved from that SAM to 2019 THEN every variable but the emissions is within 1e-4 of GAMS.
- WHEN `vintages` is left out THEN all capital moves, as before.

# Delta: templates/manage

## ADDED Requirements

### Requirement: The data of a country are made with no GAMS
Source: MAR-409, change build-country, `data/manage/gams/gtapSamV6.gms`, `inc/Base.inc`, `inc/cal`

- WHEN the calibration starts from the SAM of GAMS for Ghana or Costa Rica THEN every set, parameter,
  2014 level and fixed cell the model reads is GAMS's (`data/manage/gtap9_build`), with the gases
  converted in both.
- WHEN `build_country("COL")` starts from GTAP THEN GDP, prices, trade and debt are within 1e-4 of
  GAMS; what is left is the balancing of the SAM.
- WHEN the emissions of a gas other than carbon dioxide are read THEN they are converted from tonnes of the
  gas to CO2 equivalent (`WARMING`), and the national inventory is matched.
- WHEN the inventory of waste is shared out THEN the output of public services (`osg`) takes it, or water with
  `waste="wtr"`, as upstream; the comparisons with GAMS use `"wtr"`.
- WHEN the same country is asked for again THEN it is read from the cache; other options, data or code
  make it again.
- WHEN a region has no data on foreign debt THEN it has none, and Walras holds.
- WHEN a region has no population or demand parameters, or a download is not the expected file, THEN it is
  an error that says so.

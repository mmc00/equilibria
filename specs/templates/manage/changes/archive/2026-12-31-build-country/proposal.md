# MANAGE's data for a country, made in Python

## Why

A MANAGE base came from a run of GAMS, so a new country needed GAMS and LibreOffice.

## What changes

- `equilibria.manage.build_country(region, last_year)`: from GTAP 9 to the data `load` gives. Its
  steps are in `templates/manage/build`: the SAM adapted to the model and balanced, the bridge file,
  the emissions, the household's demand and the base year with its closure.
- The result is saved and read again; the World Bank's data are downloaded the first time.
- Methane, nitrous oxide and fluorinated gases are converted to CO2 equivalent. Upstream does not do it
  for GTAP 9 (`loadGtap.gms`, `gwp = 1`); its solve of the national inventory is then infeasible and
  its program goes on.
- The inventory of waste goes to public services, where GTAP 9 has that methane, and not to water;
  `waste="wtr"` is upstream's choice.
- A country with no data on foreign debt has none; upstream has it pay on a debt of 0, which the model
  loses.

## Issues

MAR-409.

## Impact (areas, ADRs)

`templates/manage`, the door, the wheel (+0.4 MB). ADR-0010, ADR-0012. Not here: stocks, margins, VAT,
vintages of capital (MAR-406) and several households, which GTAP's bridge file never has.

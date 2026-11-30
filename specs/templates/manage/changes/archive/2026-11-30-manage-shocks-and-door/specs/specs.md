## ADDED Requirements

### Requirement: Shocks reproduce GAMS's shock runs
Source: change manage-template, ADR-0003, ADR-0008, `data/manage/gha_gtap9_shocks`

`shocks.shock_exercise(name)` must run each of the five shocks of `SHOCKS`
(`tariff_half`, `vat_up`, `oil_price`, `agri_labour`, `gov_spending`) with the
recipe `manage_shock_year`: the shock file's changes and the cells it fixes
(`hold_cells`) applied after the year step, in the order of `run.gms`. Every cell
of both years must match the shock's recorded GAMS run through
`compare/maps/manage.yaml`. A shock whose single solve does not converge from the
baseline (`tariff_half`, `oil_price`) must be applied in IPOPT steps of its
`steps` field, never by loosening a tolerance.

### Requirement: ManageTemplate stays pending until it has a closure class
Source: change manage-shocks-and-door, ADR-0012

`ManageTemplate` must be listed in `core.door.PENDING`, with the reason that it has
no closure class of its own, until a real closure switch exists (MAR-269). Its
pieces (`ManageTemplate`, `manage_one_year`, `shock_exercise`, `manage_shock_year`,
`SHOCKS`) are used from `equilibria.templates.manage`.

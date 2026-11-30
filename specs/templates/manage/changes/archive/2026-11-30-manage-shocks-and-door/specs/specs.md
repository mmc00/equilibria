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

### Requirement: The equilibria.manage door
Source: change manage-template, ADR-0012

`equilibria.manage` must satisfy the door contract of `core.door` and be listed
in `DOORS`: `load`, `ManageTemplate`, `ClosureConfig`, the recipe factory
`manage_one_year`, `Exercise` (the core's) and `results`, plus the shock pieces
`shock_exercise`, `manage_shock_year` and `SHOCKS`. Each name must be the same
object as in `equilibria.templates.manage`, except `load`, `results` and
`ClosureConfig`. `ClosureConfig` is descriptive only: MANAGE's closure is held by
the template's free masks and the shock's hold cells.

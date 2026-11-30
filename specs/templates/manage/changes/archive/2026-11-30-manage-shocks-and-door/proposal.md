# MANAGE shocks and the equilibria.manage door

## Why

The change `manage-template` built the one-year Ghana run. Its shocks (PR #303)
and its public door were never written as requirements, so the baseline did not
say what the template must do with a shock or how a user reaches the model.

## What changes

- Requirement: the five shocks of `SHOCKS` reproduce GAMS's shock runs, two of
  them in IPOPT steps.
- Requirement: the door `equilibria.manage` (ADR-0012), a package under
  `src/equilibria/manage/` (`areas.toml` points to it, not to a `manage.py`).

## Issues

Relates to MAR-258 (Task 11 of the plan) and #303.

## Impact (areas, ADRs)

Area `templates/manage`. Relies on ADR-0003, ADR-0008, ADR-0012. No ADR is created.

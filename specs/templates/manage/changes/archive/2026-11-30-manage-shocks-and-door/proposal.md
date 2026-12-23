# MANAGE shocks, and its door kept pending

## Why

The change `manage-template` built the one-year Ghana run. Its shocks (PR #303)
and its door status were never written as requirements, so the baseline did not
say what the template must do with a shock or why it has no door.

## What changes

- Requirement: the five shocks of `SHOCKS` reproduce GAMS's shock runs, two of
  them in IPOPT steps.
- Requirement: `ManageTemplate` stays in `PENDING` (ADR-0012) until it has a
  closure class; its door comes with MAR-269.

## Issues

Relates to MAR-258 (Task 11 of the plan) and #303.

## Impact (areas, ADRs)

Area `templates/manage`. Relies on ADR-0003, ADR-0008, ADR-0012. No ADR is created.

# A SAM read from Excel keeps each cell in its account

## Why

See `specs/templates/pep/changes/archive/2026-12-24-pep-load-time-data-checks/proposal.md`.

## What changes

`babel/sam_checks.py`, and `load_sam_4d` stops on a wrong SAM and no longer drops accounts.

## Issues

MAR-330.

## Impact (areas, ADRs)

`data`. No ADR.

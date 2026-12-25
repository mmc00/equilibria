# Data specification

Last synced: 2026-12-24

## Purpose

Reading and writing model data (HAR, GDX, SAM, MIP), the datasets bundled
with the package, and the record of where every reference file under `data/`
came from (ADR-0010).

## Scope

The code prefixes listed under `data` in `specs/areas.toml`, and the `data/`
folder. Model equations and solvers are out.

## Requirements

Add one block per behavior below this paragraph, in this form (the name is
the requirement's identity):

```markdown
### Requirement: <name>
Source: <issue, PR, ADR or paper that justifies it>

State the behavior in one or two sentences using "must" or "shall".
```

### Requirement: A SAM read from Excel keeps each cell in its account
Source: MAR-330, change pep-load-time-data-checks

`load_sam_4d` must give each value the row and column account it has in the sheet. It must
raise a `ValueError` that names the file when an account appears twice, when a cell has
text, and, unless `check=False`, when an account does not balance.

- WHEN a good and a sector share a name (`I.AGR`, `J.AGR`) THEN both are kept.
- WHEN a raw SAM is read with `check=False` THEN its gaps do not stop the load.

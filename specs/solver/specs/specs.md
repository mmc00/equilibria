# Solver specification

Last synced: 2026-12-03

## Purpose

How equilibria solves a model: the Pyomo solvers (IPOPT, PATH, the PATH C
API), the Newton trust-region solver shared with the family (JAX) backend, the
family backend itself, and the limits a solve runs under.

## Scope

The code prefixes listed under `solver` in `specs/areas.toml`. The driver and
the recipe are the `blocks` area (`src/equilibria/core/`); a template's own
solve strategy is its template's area.

## Requirements

Add one block per behavior below this paragraph, in this form (the name is
the requirement's identity):

```markdown
### Requirement: <name>
Source: <issue, PR, ADR or paper that justifies it>

State the behavior in one or two sentences using "must" or "shall".
```

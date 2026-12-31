# Equations specification

Last synced: 2026-12-31

## Purpose

Show the equations each model solves, generated from its blocks, and compare two models.

## Scope

In: describing blocks, printing equations, translating names, comparing. Out: solving, and PEP,
whose equations are not in blocks. Its code is `src/equilibria/equations/`.

## Requirements

### Requirement: A block shows its own equations

`equations.show("<model>:<block>")` MUST print every equation of the block as LaTeX, generated
from the block's `build_expression`, with the names of the code. No LaTeX of an equation is
written by hand.

#### Scenario: The production block of GTAP v7

- **WHEN** a user calls `equations.show("gtap7:production")`
- **THEN** the 10 equations of the block are printed, with sums written with `Σ` and with the
  names of the code

#### Scenario: The names of the original

- **WHEN** the user adds `names="gempack"` or `names="gams"`
- **THEN** the same formulas use those names, and a name with no translation is listed

### Requirement: A printed formula is the equation the model solves

Every printed formula MUST give the same value as the block's own expression in every cell, at
random levels, to 1e-9 relative, on the sample base and on a second dataset. An equation that
cannot be described MUST raise an error that names it.

#### Scenario: A wrong index

- **WHEN** total supply is printed with `x[r,i,i]` instead of the sum over activities
- **THEN** the check fails on the sample base

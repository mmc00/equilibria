# Equations specification

Last synced: 2027-01-01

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

#### Scenario: The blocks of GTAP v7

- **WHEN** a user calls `equations.show` with `gtap7:supply`, `gtap7:factors` or
  `gtap7:closure`
- **THEN** the 3, 8 and 10 equations of the block are printed, each with a line that says what
  it is

#### Scenario: The demand of GTAP v7 under each closure

- **WHEN** a user calls `equations.show("gtap7:demand", closure=...)`
- **THEN** the 27 equations of the default closure are printed, or the 28 of a closure where the
  world return has its own, and a note says when the residual region has no equation

#### Scenario: The trade of GTAP v7

- **WHEN** a user calls `equations.show("gtap7:trade")`
- **THEN** the 25 equations of the block are printed, and a partner has its own letter, so that
  the exporter and the importer are told apart

### Requirement: A printed formula is the equation the model solves

Every printed formula MUST give the same value as the block's own expression in every cell, at
random levels, to 1e-9 relative, on the sample base and on a second dataset. An equation that
cannot be described MUST raise an error that names it.

#### Scenario: A wrong index

- **WHEN** total supply is printed with `x[r,i,i]` instead of the sum over activities
- **THEN** the check fails on the sample base

#### Scenario: A parameter that lost its name

- **WHEN** a share or an elasticity reaches the formula as a plain number, also if it is 0 in
  the data
- **THEN** the formula is not printed, and the error names the equation

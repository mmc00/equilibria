# Equations as LaTeX, and two models side by side

## Why

A reader of equilibria cannot see the equations a model solves without reading Python. The
only written correspondence is a hand-made table (MAR-294). For a paper, for a JOSS review and
for anyone choosing between models, the software should show its own equations, and show where
two models differ. Written by hand, they would drift from the code.

## What changes

- `equations.show("gtap7:production")` prints the equations of a block as LaTeX, generated
  from the block's own code, with the names of the code.
- `names="gempack"` or `names="gams"` prints the same equations with the names of the original.
- `equations.compare("gtap7:production", "manage:production")` puts two models side by side,
  equation by equation, with common symbols, and marks what differs.
- Output in a notebook, HTML, `.tex` and PDF.
- Every printed formula is checked against the equation the model solves.

## Issues

MAR-329. It uses the pairs of MAR-294.

## Impact (areas, ADRs)

New area `equations` (`src/equilibria/equations/`). No block changes in the first step, so no
number can move. ADR-0009 (names) and ADR-0017 (stable names) apply; the module stays outside the
stable list until it has been used.

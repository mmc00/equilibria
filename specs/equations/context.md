# Equations context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `src/equilibria/compare/maps/*_names.yaml`: parity reports read them too; add columns, do not
  change the pairs.
- `src/equilibria/blocks/`: an edit made only to describe a block must leave its numbers equal.

## Commands

No code yet: see the change `equations-as-latex`.

## Risks

- A formula with a wrong index can still have the right value when two sets share labels
  (`eq_xs` on `gtap7_3x3`): check it on a base where no two sets share a label.

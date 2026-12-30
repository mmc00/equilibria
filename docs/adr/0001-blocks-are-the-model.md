---
status: accepted
date: 2026-09-17
---

# Blocks are the model; a monolith is only a starting point and an oracle

In every template the model is the composition of its blocks. A monolithic
implementation (one file that writes every equation) may exist while a template
is being built, as a starting point and as a parity oracle, but it is not the
model and the goal is always to retire it. New features, closures and exercises
go into blocks only; nothing new is added to a monolith.

GTAP shows why. The block path (`blocks/gtap/`, composed in
`templates/gtap/gtap_block_model.py`) became a functional superset of
`templates/gtap/gtap_model_equations.py`: it has `capFlex`, `capFixDp` and
`base_calibrated=True`, which the monolith never had, and only the block path
can be checked against GEMPACK. The gates moved to the blocks one by one; the `nl`
gate, the last one that read the monolith, moved in December 2026, and the monolith
was then deleted (MAR-402). Its last version is in the tag `v1.0.1`.
PEP is earlier on the same road: it still has both the monolith
`templates/pep_model_equations.py` and the Pyomo rebuild `templates/pep_pyomo/`.

## Considered Options

- **Keep both implementations as peers, each checked against an oracle.** This
  redundancy is what exposed the Fisher snapshot bug, but it doubles gate time
  and every model change has to be written twice. Rejected.
- **Delete the monolith at once.** Rejected while it was what the `nl` gate checked
  against GAMS. Done in December 2026, when that gate measured the blocks.

## Consequences

A template that still has a monolith carries an open change to retire it. GTAP
has none since December 2026. PEP has no such entry yet and needs one.

## Sources

- `docs/notes/architecture/monolith_vs_blocks.md`

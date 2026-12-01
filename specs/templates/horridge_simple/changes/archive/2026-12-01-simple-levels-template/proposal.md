# Horridge and Pearson's SIMPLE as a levels blocks template

## Why

SIMPLE (`data/horridge_simple/simple.tab`) is the smallest GEMPACK model with
recorded GEMSIM runs in the repo: 4 shocks x 2 closures x 3 datasets (MAR-274,
#306). Porting it from its linearized TABLO to levels blocks is the first port of
a GEMPACK model done from the TABLO alone, and the material for a future
`gempack-to-blocks` skill.

## What changes

- A new template `src/equilibria/templates/horridge_simple/`: HAR reader, cmf
  reader, calibration (base prices 1), model-specific blocks, template, recipe,
  shock step.
- The shared `CESTree` gains a Cobb-Douglas branch for sigma = 1 (two Armington
  goods and every final user need it).
- A comparison against GEMSIM's `sl4dump.har` and `updated.har` in levels, for
  every reference run, measured before any tolerance is set.

## Issues

- MAR-274 (Linear).
- #306: the GEMPACK references this change compares against.

## Impact (areas, ADRs)

- New area `templates/horridge_simple`.
- `src/equilibria/blocks/production/ces_tree.py` (area `templates/simple_open` in
  `specs/areas.toml`): the sigma = 1 branch, with its own delta in that PR.
- `compare/maps/` (area `parity`): the names dictionary for SIMPLE (ADR-0009).
- Relies on ADR-0001 (blocks), ADR-0003 (shock in the shock block, GEMPACK
  percentages), ADR-0005, ADR-0008 (GEMSIM decides), ADR-0011 (recipe),
  ADR-0013 (`CESTree`). ADR-0012: a door or a `PENDING` entry.
- Design: `design.md` in this folder.

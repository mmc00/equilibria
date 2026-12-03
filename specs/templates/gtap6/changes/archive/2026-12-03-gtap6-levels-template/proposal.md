# Purdue GTAP 6.2 as a levels blocks template

## Why

GTAP 6.2 (`data/gtap6/gempack_purdue62/gtap.tab`, Purdue, September 2003) is the
second GEMPACK model with recorded GEMSIM runs in the repo: 5 shocks x 2 closures
x 3 datasets (#310). It is the second case of MAR-274 and the first test of the
`gempack-to-blocks` skill on a full multi-region model: 210 linearised equations,
234 reported variables, a CDE household, a global bank, and a numeraire that is
a Divisia index.

## What changes

- A new template `src/equilibria/templates/gtap6/`: HAR reader, cmf reader
  (exogenous list and `swap`), calibration (base prices 1), the blocks, the
  template, a recipe that walks the shock in K step periods, and the shock step.
- Reuse of the shared `CESTree` (production, Armington, bilateral imports,
  government, margins), `CDEDemand` (private demand) and `AgentPrices`; three
  shared-block questions for the maintainer (multi-set owners, sigma < 0 in
  `CESTree` for the sluggish CET, the money-metric row).
- Model-specific blocks for the regional household, the global bank and
  investment, the trade margins and bilateral price wedges, the markets, and the
  Divisia rows (numeraire, real wage, psave).
- Post-solve steps for the Divisia report indices and the welfare decomposition.
- A comparison against GEMSIM's `sl4dump.har` and `updated.har` for every
  reference run, measured before any tolerance is set.

## Issues

- MAR-274 (Linear).
- #310: the GEMSIM references this change compares against.
- #309: the `gempack-to-blocks` skill this port follows.

## Impact (areas, ADRs)

- New area `templates/gtap6`.
- Possibly `src/equilibria/blocks/production/ces_tree.py` and
  `src/equilibria/blocks/demand/cde.py` (area `templates/simple_open`), only if
  the maintainer chooses the shared-block options of open questions 4, 6 and 7;
  each with its own delta and the other models' suites.
- Relies on ADR-0001 (blocks), ADR-0003 (shock block, GEMPACK percentages),
  ADR-0005, ADR-0006 (blocks do not know periods: the Divisia carry is a step),
  ADR-0008 (GEMSIM decides), ADR-0011 (recipe with `step` periods), ADR-0013
  (`CESTree`). ADR-0012: a door or a `PENDING` entry.
- Design: `design.md` in this folder.

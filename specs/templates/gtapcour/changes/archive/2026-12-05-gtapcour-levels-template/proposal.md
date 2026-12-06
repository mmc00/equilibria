# GTAP Cournot (GTAPCOUR) as a levels blocks template

## Why

GTAPCOUR (`data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab`, RunGTAP 3.75's
IRTSPROF version) is GTAP 6.1 with a Cournot oligopoly, increasing returns to
scale and entry or exit of firms. It is the third GEMPACK model with recorded
runs in the repo (#320: 17 runs on the Morocco-EU 28x3 dataset, each recorded by
GEMSIM and by RunGTAP's own executable) and the first imperfect-competition
model in equilibria: no block writes a markup today (MANAGE's `p_markUpNonComp`
and `CESTree`'s docstring say so). It is the second large case of the
`gempack-to-blocks` skill (MAR-274).

## What changes

- A new template `src/equilibria/templates/gtapcour/` built on gtap6's blocks
  (not a copy): the data loader and calibration wrap gtap6's, the supply-price
  row is replaced by `@overwrite` on oligopoly cells, and the recipe, the shock
  step and the Divisia rows are gtap6's.
- A shared `Cournot` block in `equilibria.blocks` (the first
  imperfect-competition block): firms, output per firm, scale economies, the
  markups over average and marginal cost, the entry rule and the conjectural
  variation. It takes the perceived demand elasticity as an input variable, so
  another model can feed it from its own demand system.
- Two gtapcour blocks: `PerceivedElasticity` (GTAP's Armington share `ZETA` and
  the elasticity `DELAST` a firm sees) and `TaxRatio` (`del_ttaxr`, held fixed
  in the tax-replacement closures, so it needs an in-solve row).
- The shared GEMPACK Command-file reader learns `xset` and `xsubset` lines and
  set differences.
- gtapcour-only copies of the three GTAP 6.1 report forms that differ from
  6.2 (the SX_IR denominator, `CNTalleffir` over TRAD, the `dpar` sign); gtap6
  is not touched.
- A comparison against GEMSIM's `sl4dump.har` and `updated.har` for the 17
  runs, measured before any tolerance is set.

## Issues

- MAR-274 (Linear).
- #320: the GEMSIM and RunGTAP references this change compares against.
- #319: the reader of RLFULL headers the loader needs (`default.prm`).

## Impact (areas, ADRs)

- New area `templates/gtapcour` (with the new shared folder
  `src/equilibria/blocks/competition/`).
- Area `data`: `src/equilibria/babel/gempack/cmf.py` (`xset`, `xsubset`, set
  differences); SIMPLE's and gtap6's Command-file tests must not move.
- Area `templates/gtap6` is not changed. If the template needs a gtap6 hook
  that does not exist, that is a separate delta in the gtap6 area with gtap6's
  own suite.
- Relies on ADR-0001 (blocks), ADR-0003 (shock block), ADR-0004 (`@overwrite`),
  ADR-0005, ADR-0006, ADR-0008 (GEMSIM decides), ADR-0011, ADR-0013
  (`CESTree`), ADR-0014 (3-minute Pyomo cap). ADR-0012: a door or a `PENDING`
  entry.
- Design: `design.md` in this folder.

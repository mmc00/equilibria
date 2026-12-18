# results() reports every % variable of GTAP v7

Linear: MAR-345 (from MAR-340, the CEPAL comparison kit).

## Why

`equilibria.gtap.results()` translated the 32 variables of `compare/maps/gtap7.yaml`,
the ones GEMPACK also stores in levels. A GEMPACK run of GTAP v7 moves about 140 %
variables: the comparison kit for CEPAL showed equilibria reporting 30 of them and
Julia (Ivanic's package) 76. The model computes nearly all the rest; nothing
translated them.

## What changes

- `compare/gtap7_report.py` translates the other % variables of `gtapv7.tab`
  (RunGTAP 3.75, model 7.0), each from the equation that defines it there: agent
  prices and quantities (`qfa`, `ppd`, `pgm`...), incomes and utilities (`yp`, `up`,
  `u`), trade prices (`pfob`, `pcif`), the make block (`qca`, `pca`, `ps`), factor
  prices (`pfe`, `pes`, `peb`), value aggregates (`vxwreg`, `ywld`), and the
  share-weighted indices (`pxwreg`, `qow`, `psw`, `tot`, `ppriv`, `pcgdswld`...).
- The indices are Divisia along GEMPACK's path; the levels hold only the two ends, so
  each is integrated (Simpson, 64 nodes) along the path where every weight moves
  log-linearly. The trapezoid of that path is the Törnqvist index.
- The EV variables (`yev`, `ypev`, `qpev`, `upev`...) are the unknowns of the regional
  EV shadow solve: `regional_ev` and `family_regional_ev` take an optional `shadow`
  dict that receives them.
- `GTAPResults.undefined` lists the cells whose level before the shock is 0 (their %
  change is undefined; GEMPACK reports whatever its linearisation leaves there).
- `gtap7_report.excluded()` names what is not translated and why: the policy
  instruments (inputs of a run), and the terms-of-trade decomposition (`c1_*`, `c2_*`,
  `c3_*`, `tot2`, `pm_cr`: contributions along the path, not levels).

## Measured (Burfisher's 3x3, GEMSIM Gragg runs tbl46a, tbl65b, me3a)

Every moving % variable is translated or excluded. Every translated variable is within
0.05 pp of GEMSIM except: `qgd`, `qga`, `qgm` (government Cobb-Douglas at sigma 1.01,
about 0.5 % of the change), `qst` (the margin-supply cell replicate() lists) and
three investment and export-price indices (`pcgdswld`, `globalcgds`, `psw`, below
0.1 pp). On the kit's 9x10 tariff run: 131 of the 140 moving variables.

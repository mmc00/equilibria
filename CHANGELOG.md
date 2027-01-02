# Changelog

All notable changes to `equilibria` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Entries are curated milestones (user-visible capability), not an exhaustive
commit log.

## [Unreleased]

### Added
- `build_country("COL", vintages=True)`: a region of GTAP 9 with old and new capital, with no GAMS. Checked
  on Colombia against GAMS to 2019.
- MANAGE with old and new capital: `load("gha_gtap9_vintages")`, or any GAMS run with `vintages` and
  `updateOldVintage` on. Last year's capital stays in its activity, which leaves part of it idle when it
  shrinks, and only the new one moves. Checked against GAMS in every cell to 2030, the baseline and a
  VAT policy, on Pyomo and on JAX (the wheel grows by 3.5 MB).
- `equilibria.manage.build_country("COL")`: MANAGE's data for a region of GTAP 9 made in Python, with no
  GAMS, checked against the World Bank's program (GDP of Colombia within 0.002 % to 2019). Methane,
  nitrous oxide and fluorinated gases are converted to CO2 equivalent, which that program does not do for
  GTAP 9, so the national emission inventory is matched.
  Its waste goes to public services, and to water, as in that program, with `waste="wtr"`.
- `equilibria.sam_tools.sam_from_gtap(database, region)`: the SAM of a region from your GTAP database,
  for any model. It reads the names of GTAP 7 on and the classic ones, up to GTAP 10, from a HAR or a
  GDX file.
- MANAGE for Costa Rica: `load("cri_gtap9")`, every year to 2030, from GTAP 9 and checked against GAMS
  (the wheel grows by 3 MB). `data/manage/cri_gtap9/run_country.sh` makes the base of another GTAP
  region with GAMS. A policy with `baseline=` now reaches, on JAX, a year in which the government goes
  back to borrowing.
- `equilibria.equations.show("gtap7:production")` prints the equations of a block as formulas,
  generated from its code, in a notebook, HTML, `.tex` or PDF. `names="gams"` and
  `names="gempack"` write them with the names of the original. For now, the production, supply,
  factors, closure, demand and trade of GTAP v7, and the production of MANAGE.
- `equilibria.equations.compare("gtap7:production", "manage:production")` puts two models side by
  side: it pairs their equations, writes them with the same symbols and says what differs. It also
  takes a `CESTree` of your own.
- `equilibria.manage.project(data, depreciation=...)`: your own depreciation in MANAGE, from the base
  year on (the capital of 2014 is worked out again) or by year and activity. Checked against GAMS to
  2030.
- MANAGE takes your own path of GDP and population: `equilibria.manage.project(data, gdp_growth=...,
  population_growth=...)`. A policy or an emission target on it takes its baseline with `baseline=`.
  Checked against GAMS run on other paths, to 2030. The policy starts from the solution
  of that baseline, so its years before the shock are the baseline's.
- MANAGE checks every year it solves, on Pyomo and on JAX: `equilibria.doctor.diagnose(ex)` lists, per
  year, Walras, the worst equation and the changes of sign, and a year where an equation does not hold
  is no longer reported as solved. `equilibria doctor manage` also compares JAX with Pyomo and, on
  `gha_gtap9_years`, looks at an emission target over two years. The guide explains the
  dynamic calibration.
- `equilibria.manage` goes to 2030. The base `gha_gtap9_years` ships in the package (the wheel grows
  from 2.7 to 5.8 MB), and `manage_years`, `policy_exercise` and `target_exercise` are names of the
  door. `results` has a column per year, `results(policy).against(results(baseline))` gives the
  effect year by year, and `replicate` also runs the four GAMS runs to 2030.
- MANAGE (Ghana) takes an emission target: `target_exercise(cut, last)` in
  `equilibria.templates.manage.shocks` holds total greenhouse gases on a path below the baseline's
  and finds the emission tax that reaches it, checked against GAMS in every year to 2030. The
  closure is `ClosureConfig.ghg_target(cut)`.
- `equilibria.manage` runs on JAX with `MANAGE(..., backend="family")` and
  `replicate(name, backend="family")`, and has `check_steps(ex)`: it solves a run again with shorter
  steps and lists the cells that changed, since the equations can hold at more than one point.
- GTAP v7 has GEMPACK's fixed investment shares (`RORDELTA = 0`):
  `ClosureConfig.gtap_default(savf_flag="capShrFix")`, on Pyomo and on JAX. Each region keeps its
  share of world net investment. The closure accepted that name before, but had no equation for
  it and the run ended unsolved. Every cell of GEMPACK's welfare decomposition is
  matched within 1 dollar per 100,000 of income on five bases.
- GTAP v7: `equilibria.gtap.welfare_decomposition` splits the EV of each region into taxes (nine
  of them), endowments, technology, population, terms of trade and investment-saving, with
  GEMPACK's formulas. With the shock solved in four steps (`WelfarePath`) every cell is within
  3 dollars per 100,000 of income of GEMPACK's `decomp.har`. It works on Pyomo and on JAX.
- GTAP 6.2 and GTAPCOUR: `replicate(...).over_tolerance()` also judges the EV and its
  decomposition (`EV`, `EV_ALT`, `CNT*`), within 1e-7 and 1e-6 of the region's income.
- MANAGE (Ghana) runs on JAX: `MANAGE(backend="family")` in `equilibria.templates.manage.template`,
  with the same numbers as GAMS in the baseline, the five shocks and the policies to 2030. A run
  to 2030 takes 78 s against 183 s on Pyomo (one Mac, first run of the process). Pyomo stays the
  default.
- MANAGE (Ghana) runs a policy over several years with real GDP free, as GAMS's task Simulation:
  `policy_exercise(shock, start, last)` in `equilibria.templates.manage.shocks` and the closure
  `ClosureConfig.simulation()`. Checked against GAMS's runs in `data/manage/gha_gtap9_policy_years`.
- MANAGE (Ghana) solves several years in a row: `manage_years(2030)` in
  `equilibria.templates.manage.recipe`, checked against GAMS in every year from 2014 to 2030. The
  data of those years are in `data/manage/gha_gtap9_years`.
- GTAP v7 on JAX: a period that does not solve says where the solver got stuck (a country, a
  market, a price at its floor) and what to try, in a warning, in `codes[period]["why"]`, in
  `equilibria.doctor.check_run` and in the error of `results()`.
- `equilibria.gtap.load(..., drop_below=0.1)` leaves out the activities that sell less than that
  many million dollars and balances the accounts again. A warning lists them. Off by default.

### Removed
- The old welfare decomposition, which did not work: `compute_welfare_decomposition`,
  `compute_welfare_decomposition_homotopy`, `write_welview_har` and the options
  `--welfare-decomp` and `--welfare-har` of `run_gtap.py`. Use `welfare_decomposition`.
- `GTAPParameters.load_from_har(filter_config=...)`, `FilterConfig` and `filter_sam`: they removed
  small trade flows and left the accounts unbalanced, without saying so. Use `drop_below`.
- The old single-file GTAP model, `equilibria.templates.gtap.GTAPModelEquations`, and what only
  served it: `run_gtap.py` and its parity runner, `calibration_compare`, `parity_adapter`,
  `gtap_parity_pipeline` (`GTAPVariableSnapshot` moves to `variable_snapshot`) and the variable
  `EQUILIBRIA_GTAP_REF_MODEL`. The blocks replaced it. Use `equilibria.gtap`; the last version
  of the old model is in the tag `v1.0.1`.
- Old GTAP scripts that solved that model. `scripts/gtap/diff_gams_full.py` takes the place of `diff_nus333_full.py` and
  `diff_9x10_full.py`. The check of the equations against GAMS's (`nl`) now measures the blocks.

### Changed
- `gtap_static(shock_steps=...)` moves the shock on a straight line, as GEMPACK does; before, each
  step compounded the change. The final solution is the same.
- MANAGE on JAX tries whole Newton steps first and keeps the slower, safer ones for when those fail
  or change the sign of a quantity or a price. The numbers are the same.

### Fixed
- GTAP v7 reads `ESUBC`, the elasticity among intermediate inputs (header `ESBC`), as GAMS and
  GEMPACK do. It took the value of `ESUBT`. Nothing changes where the two are equal, as in every GTAP
  v7 base of the package; with your own data, where they differ, the results of a shock change.
- MANAGE: `policy_exercise` stops at once on a shock that reaches no cell or names a variable that
  does not exist. A shock with no cells ran without a word, as the baseline.
- Pyomo: an equation over a set used twice, such as `("r", "r")`, keeps all its rows. Before, the
  second index took the values of the first, and a row outside them was left out with no error.
  In the repo only GTAP 6 and GTAPCOUR have such equations, and no row was lost in the datasets
  checked.
- GTAP v7 on JAX could report a shock as solved with a wrong value, even a negative one, in a
  trade flow of a few dollars. Each equation is now also checked in its own size, the solve goes
  on when one is off, and a period that still has one ends as not solved, with a warning that
  names it. The other results do not change.
- GTAP v7: a shock that creates a factor income tax where the data have none (`tinc` on a cell
  with a zero rate) now enters the tax revenue: `ytax[r, "dt"]`, `ytaxTot` and `ytaxshr`. Before,
  the net factor price moved and that revenue stayed out, with no error.
- GTAP v7: capital can have any name, and there can be more than one capital factor:
  `params.sets.cap = ["CapRes"]` (GAMS `cap(fp)`, TABLO `ENDWC`), read from the data if they have
  it. Without it, the factors named capital, cap, k or kap are used, as before; if there is none,
  the error says what to set. Before, a second capital factor was left out with no error.
- GTAP v7: `ETRAE`, the elasticity that moves land between activities, is read by region, as in
  GAMS and TABLO: `params.elasticities.etrae[(region, factor)]`. Before, every region took the
  average; no dataset of the repo changes, because each has one value for all its regions.
  `etrae["Land"] = -0.5` still sets every region.
- GTAP v7: an activity whose data have no income tax on a factor keeps a rate of 0. Before, it took
  the average rate of that factor in the region, already in the base. Of the datasets in the
  repository only 20x41 has such cells, and their average is at most 7.2e-8.
- GTAP v7: the equation of the price each buyer pays (`eq_paa`) is written relative to that price,
  as the one of the import price already was. Before, when a good with a large elasticity (gas)
  became several times dearer, a solver could accept a wrong price. No wrong result is known.

### Changed
- GTAP v7 on JAX: a shock that does not solve in one go is tried in steps of half of it, and a
  step that does not solve is halved again, down to 1/16 of the shock (before: two steps).
- GTAP v7 on JAX: a solve that no longer gets closer stops after 60 iterations of that, not at
  300. A solve that converges does not change.

## [1.0.1] — 2026-12-27

One fix, in PEP solved with PATH. No name changes, and the numbers of the other models do not.

### Fixed
- PEP solved with PATH (`form="mcp"`) could report a solution with one equation of intermediate
  demand open, and values off by up to 0.03 %. It depended on rounding, so on the machine. Each
  equation is now paired with a variable of its own, and a solve with an open equation is
  reported as not converged. The IPOPT form (`form="nlp"`) was not affected.

### Changed
- The two GAMS programs of the PEP MCP parity tests are in the repository, in `data/pep/gams/`, and
  no longer in the installed package.

## [1.0.0] — 2026-12-26

The first stable version. The names in
[Names that do not change](https://equilibria.readthedocs.io/en/latest/guide/stable_names.html)
stay in every 1.x version: the doors of GTAP 7, GTAP 6.2, GTAPCOUR and MANAGE-WB, the SAM tools,
the data readers, `equilibria.compare` and the `equilibria` command. **Some names change one last
time**, with no alias: see Changed. The numbers of the models do not change.

### Added
- Docs: `docs/site/guide/stable_names.md` lists the names that do not change from 1.0.0 on.

### Changed
- **The names of the models are regular**: `Gtap6` is `GTAP6`, `Gtapcour` is `GTAPCOUR`,
  `ManageTemplate` is `MANAGE` and `Gtap7Replication` is `GTAPReplication`. The classes beside
  them change in the same way (`Gtap6Results` is `GTAP6Results`, `ManageResults` is
  `MANAGEResults`, `ManageReplication` is `MANAGEReplication`). There is no alias.
- `run_mip_to_sam` is `mip_to_sam`, and `run_ieem_to_pep` is `ieem_to_pep`.
- **The `equilibria` command speaks English**: the help, the errors and the summary of
  `equilibria compare` (`celdas` is `cells`, `pasan%` is `pass%`, and so on), the reasons in the
  maps that come with it, and the report of `audit_sam`. Code that looks for the old text in
  them needs the new one. The JSON and the CSV of a comparison keep their keys.
- The errors and warnings of every model are in English, and so are the examples.
- The package is no longer marked as an alpha.

## [0.12.0] — 2026-12-26

A large model on the family backend fits in a laptop: a 40x50 solves with under 9 GB, where it
took 43 GB. There is one SAM class, `SAM`. **Code that uses `Sam`, `SAM4D` or
`SAM.balance("ras")` has to change**: see Removed.

### Changed
- **There is one SAM class, `SAM`** (`equilibria.babel` and `equilibria.sam_tools`). Its
  accounts are names (`"farm"`) or a category and a name (`("J", "agr")`), and every reader
  returns it: `load_pep_sam`, `load_sam_4d`, `parse_sam`, `run_mip_to_sam`,
  `run_ieem_to_pep`. The numbers are the same (MAR-268).
- A `SAM` with a repeated account, or with an account only in the rows or only in the columns,
  is an error.
- `load_pep_sam` and `load_sam_4d` take `labels` (2 by default) in place of `rdim` and `cdim`,
  and no longer take `separator` and `sparse`.
- `SamTable` is `SAMTable`.
- Family backend: a large model needs much less memory and time. A 40x50 solves on Linux in 624 s
  with a peak of 7.8 GB, where it took 1217 s and 42.6 GB. On Windows, in a machine of 12 GB,
  it takes 692 s and 8.6 GB; reading the tables of results takes the peak to 10.8 GB. A long sum of terms of one shape is compiled
  as a table, the cell names are computed when they are read, the recorded equations are held as
  arrays, and MUMPS factors the regions one after the other and the traded goods last (from
  100,000 unknowns on). The equations do not change (MAR-363).

### Removed
- `Sam`, `SAM4D` and `SAM4DLoader`: use `SAM`. In place of `Sam(dataframe=...)`, `.dataframe`
  and `.balance_status()`: `SAM(data=...)`, `.data` and `.check_balance()`. In place of
  `to_gdx_records()`, `save_to_gdx()` and `row_elements`: `.records`, `.to_gdx()` and
  `.data.loc[category]`.
- `SAM.balance("ras")`: use `RAS().balance(sam).table`. The old method returned a SAM that did
  not balance without saying so when RAS could not balance it; the new one is an error that
  names the accounts.

### Fixed
- GTAP v7 results: a flow that is 0 in the data reports 0. When the solver left it at its
  rounding (1e-24), it could report -100 % (MAR-363).

## [0.11.0] — 2026-12-26

Every data format stops, or warns, on wrong data when it loads, and the balancing methods
share one parent class. **Some results change**: a GTAP v7 base read from GDX, a SAM built
from a MIP that does not balance, and GTAP with an elasticity of exactly 1 in the named
closures. See Changed and Fixed.

### Added
- PEP: a SAM with wrong data no longer calibrates. The error names the account that does
  not balance, with both totals and the gap, the missing or unknown accounts, and the flows
  with a wrong sign (MAR-330).
- MANAGE: a base with wrong data no longer loads. The error names the account of the SAM that
  does not balance, the flow with a wrong sign, or the 2014 level that is not the one of the
  SAM (MAR-330).
- GTAP v7: a base read from GDX has the checks of one read from HAR, and no longer loads when
  the data are wrong. **A base without its elasticities stops**: before, it loaded with all of
  them empty and without a warning (MAR-330).
- IEEM: a raw workbook with text in a cell, columns in another order than the rows, an empty
  row inside a group or a repeated account no longer loads. One that does not balance loads
  with a warning that names the accounts (MAR-330).
- MIP: a workbook with text in a cell, columns in another order than the rows, a repeated
  product or a final demand that is not recognized no longer loads. One that does not balance
  loads with a warning that names the products and industries (MAR-330).
- Balancing: every method is a class with one parent, `Balancer`, and balances a SAM or a MIP
  in the same way: `GRAS().balance(sam)`, `GRAS().balance(mip)`. The functions that were there
  give the same numbers.
- SIMPLE: a HAR with wrong data no longer loads. The error names the sector whose costs and
  sales differ, with the limit of `simple.tab`, or the cell that is negative or not a number
  (MAR-330).
- Docs: `docs/site/guide/sam_accounts.md` compares the models in tables: their accounts, how
  households, governments and investment decide, what
  is checked when the data load, and what `equilibria doctor` checks. The guide of each model
  has its SAM in percent of GDP.

### Changed
- `run_mip_to_sam` balances the MIP with the `balancing_method` that is asked for. Before, it
  only wrote its name, and every option gave the same SAM. **The SAM of a MIP that does not
  balance changes**; `balancing_method="none"` stays close to the old one. It warns that
  `product_tax_rates` is not used.
- GTAP: `ClosureConfig.gtap_default()`, `unemp()` and the `gtap7_gempack` closure solve an
  elasticity of exactly 1 as Cobb-Douglas, as GEMPACK does; before, they used 1.01, as the GAMS
  model of 2018. **Results change**: with tariffs up 10 %, by up to about 0.1 percentage points
  in government and transport margin demands. The 34 recorded Burfisher runs that `replicate()`
  can express now match GEMSIM in every cell (before, 20 cells were out). To keep the old numbers,
  or to compare with GAMS, pass `unit_sigma="gams"`. `GTAPClosureConfig()` does not change
  (MAR-367).
- `load_sam_4d` stops when an account does not balance or appears twice; `check=False` reads
  a raw SAM.

### Removed
- `unique_elements` of `load_sam_4d`, `load_pep_sam` and `SAM4DLoader`.

### Fixed
- GTAP v7: a base read from GDX gives the same parameters as from HAR. **Its results change**
  when more than one activity uses land or natural resources: land moved freely between
  activities, and so did natural resources, which are fixed. With 10x7 and tariffs up 10 %,
  11 % of the cells were more than 0.1 % away from GAMS; now all are within it. `ESUBG`,
  `RORFLEX` and `ESUBS` were left out for 1, 10 and 1, and a `SUBPAR` of zero for 1. The factor
  taxes and subsidies of the file (`FTRV`, `FBEP`) are read (MAR-379).
- `load_mip_excel` reads a sheet with a row of imports per product, and the production `X` has
  the imported inputs.
- `balance_ras` took a SAM that balanced out of balance when it had negative cells, such as a
  fall in stocks: with the SAM of Costa Rica for 2016, investment ended 2.4 % off. A gap of
  rounding size is now left alone, and a matrix with negative cells is scaled with GRAS
  (Junius and Oosterhaven, 2003). A SAM that still does not balance is an error (MAR-330).
- `load_pep_sam()` and `load_sam_4d()`, called with their defaults, put values in the wrong
  accounts of a SAM where a good and a sector share a name. The PEP calibrators did not use
  that default, so their results do not change.
- PEP: a GDX with no readable SAM gave a model with a GDP of zero; now it is an error.
- `load_bundled("pep")` works.

## [0.10.0] — 2026-12-24

`equilibria doctor` checks a model on your own data, and a GTAP base with wrong data stops
at the load.

### Added
- `equilibria doctor MODEL [DATA]` (`equilibria.doctor.check_model`) checks a model on
  any dataset, yours included, with no other program: the data are an equilibrium before
  any solve, the equations hold after a shock, Walras' law holds, and prices scale with
  the numeraire while quantities stay. For `gtap`, `gtap6`, `gtapcour`, `simple_open`,
  `horridge_simple` and, for the solution and Walras, `manage`. Installed with `pip`,
  `simple_open` needs a folder of yours (its example is not in the package) and
  `horridge_simple` does not run: it reads only the repository's `data/`.
- GTAP v7: a base with wrong data no longer loads. `load` stops with an error that names
  the account, the cell and the gap when the flows do not balance, a header is missing, a
  sign is wrong, or the regions or sectors are not in the order of `sets.har` (MAR-330).
- GTAP 6 and GTAPCOUR: the same for their bases. GTAPCOUR also checks that the oligopoly
  headers (`CVR`, `SCAL`) are over the goods that `OLIG` marks (MAR-330).

### Fixed
- The JAX cache in `~/.cache/equilibria/family` no longer grows without limit: records
  that no run has used for 7 days are removed when new ones are made.
- GTAP v7: an activity with a tiny output (a GTAP filler value, such as 26 dollars) starts
  from its own level, as in GAMS, not from a floor of 10,000 dollars; and on the JAX
  backend an activity with no output has its prices fixed. Such a model now solves its
  check on JAX; its shock may still fail (MAR-370).
- GTAP v7: Pyomo with PATH no longer stops at a wrong point and says "optimal" on data with
  gas as a separate good (GTAP 10A 40x10): the import price row now shows a wrong price,
  and a period whose Walras gap is not zero fails (MAR-371).
- GTAP v7: Pyomo with PATH no longer says "optimal" at a wrong point on data where a region
  has a SUBPAR near zero, such as Switzerland in GTAP 10A with 41 regions: the scaling given
  to PATH was inverted for the variables, and a tiny CDE share factor is now measured in its own
  units. With tariffs up 10 % the 20x41 now gives the same solution as JAX, in about 15
  minutes: use `backend="family"` (JAX) for data of that size (MAR-371).
- GTAP v7 on JAX: a shock that does not solve in one go is tried again in two steps, with a
  warning. The 40x10 with tariffs up 10 % needs it (MAR-371).

## [0.9.1] — 2026-12-22

A sluggish factor's price follows GEMPACK and GAMS, and unemployment closures reuse
the compiled kernels.

### Fixed
- GTAP v7: a sluggish factor (land) keeps its CET price row instead of a plain sum of
  quantities. On the 10x7 with tariffs up 10 %, Japan's land price was 0.21 pp off
  GEMPACK and GAMS (MAR-369).
- The copy of the GAMS GTAP v7 reference model divides `sigmamg` by the freight of its
  own margin commodities, not of all of them. Results of equilibria do not change; the
  GAMS reference did, on data with several margin commodities (MAR-372).
- Windows: the `family` extra installs jax below 0.12.2 (released 2026-12-21). With
  0.12.2 about half of the runs stopped for good, at 0 % CPU and with no error, while
  loading MUMPS or mpi4py after JAX had started.
- The cache of compiled programs works again with jax 0.12.2, which had turned it off
  with a warning ("JAX's internals changed").

### Changed
- Closures built by name, such as `ClosureConfig.unemp()`, keep the disk caches on: a
  second scenario loads the compiled kernels instead of compiling them again (MAR-362).
- The GTAP reference datasets of the repository come from the free GTAP 10A database
  (MAR-326).

## [0.9.0] — 2026-12-17

`results()` of the GTAP v7 door reports every % variable of a GEMSIM run.

### Added
- `equilibria.gtap.results()` reports every % variable of GTAP v7 that a GEMSIM run
  moves, not only the 32 of `gtap7.yaml`: agent prices and quantities, incomes and
  utilities, trade and factor prices, value aggregates, the share-weighted indices
  (Divisia, integrated between the two solved points) and the EV system (`yev`,
  `ypev`, `qpev`...). `gtap7_report.excluded()` names what is left out (policy
  instruments and the terms-of-trade decomposition) and `GTAPResults.undefined` the
  cells with no % change. On Burfisher's 3x3 GEMSIM runs every variable is within
  0.05 pp, or a bound the test names (MAR-345).

### Fixed
- The JAX backend picks MUMPS only when pymumps has its compiled part
  (`DMumpsContext`); a broken pymumps falls back to SuperLU with the reason in the
  warning instead of failing every solve. `equilibria doctor` locates pymumps without
  importing it in its own process, so a broken one no longer stays loaded (#361).

## [0.8.0] — 2026-12-17

The GTAP v7 door speaks GEMPACK, GTAPCOUR reads public RunGTAP data and chains
periods, and the JAX backend runs with no setup.

### Added
- GTAP v7 door: `shock()` in GEMPACK names (checked for arity and exogeneity before
  any build), `ClosureConfig.unemp()` (GEMPACK's unemployment swap), `rate_cut()`
  (RunGTAP's rate% as `tms` cells), and `experiments()` / `replicate()` to rerun a
  recorded GEMSIM run and compare every cell (#347).
- GTAPCOUR: a database outside `data/`, the closure of a Command file with its swaps,
  a Hermite shock path on JAX (#336); two public RunGTAP datasets, 3x3 and 7x5 (#353);
  consecutive periods on `gtapcour_10x10` from the updated database (#354); a script
  that times a Command file on GEMPACK's machine (#349).
- GTAP 6.2: `RORDELTA = 0` from the data in GlobalBank (#353).

### Changed
- The JAX (family) backend needs no environment variables: `backend="family"` is
  enough. `EQUILIBRIA_GTAP_SOLVER` and `EQUILIBRIA_GTAP_SOLVE_NLP` are no longer
  required (a different value is still refused), and Newton factorizes with MUMPS
  when pymumps is installed, SuperLU with a warning when not (#358).
- `results()` of every door (`gtap`, `gtap6`, `gtapcour`, `manage`) raises when a
  period the run solved did not reach `"optimal"`, naming each one and its code
  (`Exercise.require_solved`). Before, `gtap` only logged a WARNING and the other
  doors did not look: without PATH the Pyomo route returned 0 % everywhere (#356).

### Fixed
- `equilibria doctor` factorizes a 200x200 matrix with MUMPS in a child process
  instead of only importing pymumps: on Windows, without the conda environment's
  `Library\bin` on PATH, pymumps imports and then kills the solve with no message
  (0xC06D007F); doctor now reports it and names the folder (#356).
- JAX backend: factor masks follow `xfflag`, as the factor equations do; a base with
  factor payments between 0 and 1e-12 (seen on a GTAP 12 base) no longer stops with an
  MCP gap (#346). Compiled AOT entries are keyed by the host's CPU flags, so a cache
  restored on another CPU is recompiled instead of crashing (#344).

### Documentation
- Installing MUMPS for the JAX backend, Windows included, with the Intel Fortran
  build (#348, #350).

## [0.7.0] — 2026-12-08

New models, a front door for each, and a JAX backend that runs them without a Pyomo
model.

### Added
- Front doors: `equilibria.gtap`, `equilibria.gtap6`, `equilibria.gtapcour` and
  `equilibria.manage`, each with `load`, its closures, `Exercise`, `results()`, a
  quickstart and a parity matrix in the guide (#277, #328, #329, #330).
- **GTAP 6.2** in levels from blocks, in parity with GEMSIM on 3x3 and 10x7 (5 shocks
  × 2 closures), with GEMSIM references for the 20x41 tariff runs (#310, #312, #313).
- **GTAPCOUR** (GTAP 6.1 with Cournot oligopoly) on GTAP 6.2's blocks and a shared
  Cournot block: parity with GEMPACK in all 17 recorded runs (#320–#327).
- **MANAGE-WB** (the World Bank's model, Ghana 2015): parity with GAMS in every cell
  of the one-year run and of five shocks (#283–#304).
- Horridge's **SIMPLE** from blocks in levels, in parity with GEMSIM over 27 runs
  (#306, #308), and Hosoe's **stdcge** in the simple open economy (#247).
- **JAX (family) backend**: the same models as JAX arrays, solved by a Newton
  trust-region method with MUMPS, with no Pyomo model. GTAP 7 (AlterTax, Burfisher's
  exercises with `@overwrite`, regional EV), GTAP 6.2, GTAPCOUR and the simple open
  economy match the Pyomo route (#237, #264, #284, #289, #298, #318, #327). A warm
  20x41 AlterTax run takes less time than before (#286, #302, #305, #314–#317).
- New blocks: `CESTree` (a CES tree read from a nest table), dual-form Armington and
  CET, CDE demand, and Cournot (#290–#292, #323).
- The HAR reader reads the RLFULL headers of old GEMPACK files, and the `.cmf` reader
  reads `xset` and `xsubset` (#319, #322).
- A uniform shock, and the linearization study at every shock size (#271).
- A Pyomo run stops at 3 minutes and says to run it on JAX (#311).
- Recorded references: GEMPACK AlterTax runs for the 8 GTAP v7 datasets (#228), GAMS
  runs of MANAGE (#283), and GEMSIM runs of SIMPLE, GTAP 6.2 and GTAPCOUR (#306,
  #310, #312, #320, #321, #325).

### Changed
- One driver for every model: `Exercise(template, recipe).run()`, where the recipe
  lists the periods and what each one does (#244, #251, #258, #262–#266, #269).
- AlterTax no longer recalibrates per period what GAMS does not (#243).

### Removed
- The old GTAP drivers: the old Pyomo multiperiod driver and its period recipe, and the
  old family (JAX) driver and its period recipe. Every GTAP run, on both backends, goes
  through the core driver: `Exercise(GTAP(params, closure, backend=...), gtap_static(...)).run()`
  (`equilibria.core.exercise`, `equilibria.templates.gtap.template`,
  `equilibria.templates.gtap.recipe`). Code that imported the old modules gets an
  `ImportError`; the options of the old entry points are arguments of `gtap_static`
  (`solve_base`, `solve_check`, `mute_welfare`, `seed_from_prior`, `shock_steps`,
  `shock_method`, `trade_balance`). No number changes (gtap-on-core PR 4).

### Fixed
- `gtap6_path()` and `gtapcour_path()` pick the JAX Newton for a JAX model: the
  quickstarts' `backend="family"` failed with `no attribute 'pyomo'` (#332).
- A warning on `@overwrite` hooks left from a previous build (#240); Johansen's linear
  step for period-only cells (#259); a seed GDX must exist (#273); the MUMPS instance
  ends before Pyomo restarts it (#274); the parity cascade's layers read the gate case
  and start at the GAMS point (#268, #275, #278, #279).

## [0.6.4] — 2026-11-10

The release the paper's replication package is built from; no change to any number.

### Added
- GAMS CES reference results for the 3x4 aggregation (4 NLP with local IPOPT, 4 MCP on NEOS)
  and four matching rows in the GTAP parity matrix: Table A1 now covers all 40 combinations
  (#232).

### Changed
- CI runs the test suites in parallel groups planned by file under a time budget (#230, #233).

## [0.6.3] — 2026-11-09

Fixes to the paper's replication package; no change to any number.

### Fixed
- `scripts/gtap/run_parity_gates.py` ends green outside a git checkout
  (the replication zip has no `.git`): Table A1 no longer reports FAILED
  after its tests pass.

### Added
- `scripts/paper/notebook_exercises.py` and the `run_tables.py` steps
  `table3a_notebooks` and `table3_notebooks`: the Table A2/A3 rows of
  TBL65B, TBL94, ME3C and ME9A (closures built in a notebook) are now
  measured from the repository, one exercise per process.

## [0.6.2] — 2026-11-08

The release the GTAP paper's tables are measured on.

### Added
- `equilibria doctor` checks the installation a solve needs (#218, #219).
- End-of-solve summary panel (Walras, residuals, worst equations), a warning
  when a solved variable rests on its floor, and the same output on the
  `equilibria` logger (#217).
- GAMS NLP references for gtap7_15x10 and their gate rows (#220).

### Fixed
- The CDE household share recalibration uses GAMS's denominator: 15x10
  altertax ifSUB=0 NLP check 53% → 100% (#221).
- Altertax Armington shares (`alphad`/`alpham`) keep their base calibration,
  as in GAMS, instead of being re-derived every period: 15x10 altertax
  ifSUB=0 NLP shock 99.45% → 100% (#222).

### Changed
- Version tags publish to PyPI with Trusted Publishing (#216).
- Job-list drivers are no longer hashed as inputs of the results they run
  (#220).

## [0.6.2a1] — 2026-11-05 (pre-release)

First release on PyPI, an early alpha: the API can still change before
0.6.2. `pip install "equilibria[path]"` now solves the README quickstart in a
clean environment.

### Fixed
- The GTAP PATH solve finds the PATH libraries by platform (it assumed the
  macOS-arm64 file names) and treats LUSOL as optional.
- Without PyNumero's ASL library, which pip does not install, the Jacobian
  defaults to `reverse_numeric`. Before, the callbacks failed to build and the
  quickstart returned code 0 with an EV of ~1e-6 instead of -0.108.

### Changed
- New `path` extra (`path-capi-python`); the sdist ships only the data files
  the wheel bundles (78 MB → 2.2 MB).


### Fixed
- GTAP7 pure 5x5 ifSUB=1 MCP shock parity closed: 92.35% → **100%** (MCP
  gate 18/18 rows green, floor restored 92 → 99). The "multi-root pet/pe
  export block" was a spurious complementarity corner FABRICATED by Python:
  GAMS declares every quantity as a free variable (its MCP rows must hold
  with F=0 exactly), while Python's `NonNegativeReals` box let PATH park
  `xw=xet=0` and read the violated `pet==ps` row as bound slack. `xw`/`xet`
  are now free (`Reals`); the June 15x10 "autarky corner / crash jumps
  basins" episode was the same class. PATH options now default per mode to
  the options each reference family was actually solved with (pure bundles
  carry no `path.opt` → PATH defaults; altertax bundles → the tight inlined
  set), which also keeps 15x10 pure ifSUB=0 at 100%.

### Changed
- **Breaking:** GTAP shocks are written into the ShockBlock of the
  multi-period model with `apply_shock(m, {instrument: {cell: pct}})`, as a
  GEMPACK % change converted per instrument (`GEMPACK_KIND`). The old
  `apply_shock(params, ...)` helper, `apply_tariff_shock`,
  `list_shock_targets` and `ShockMode` are removed, and
  the old Pyomo multiperiod driver no longer takes `lambdava_shock` / `qe_shock`: it reads
  the shock from the model. Without a shock it still applies the default
  +10% tariff; a shock that leaves every cell at its check value is rejected.

### Added
- `equilibria.compare` (first cut, #126): compare two solutions of the same
  model cell by cell, in levels. Sources `from_gdx` (GAMS), `from_pyomo` and
  `from_dict` produce a common `Solution`; a user-declared `Mapping` (YAML or
  dict) sets names, dimension order, element/period renames and a per-variable
  tolerance (relative, with an absolute floor; no defaults). `compare(a, b,
  mapping)` returns a `Report` with per-variable and global summaries,
  exclusions and unmatched cells (`to_json()`).
- F-docs: restructured documentation site (six sections), architecture
  overview, templates overview, artifact-style parity matrices
  (NLP vs NLP / MCP vs MCP for GTAP and PEP), expanded API reference,
  this changelog, and a `docs-build` CI job.

### Fixed
- GTAP7 15x10 altertax shock parity closed: 94.5/95.8% → **99.5/99.5%** @1%
  (gate floors 94/93 → 99/99), no regression on any other dataset. Three
  stacked causes: (1) the June Armington-shares fix was orphaned on an
  unmerged branch — recovered by cherry-pick; (2) the reference GDX violated
  its own `xfeq` (negative factor demands) — regenerated one-shot on NEOS
  with tight PATH options (`convergence_tolerance 1e-10`, inlined
  `path.opt`); (3) under altertax-CD the GAMS `pxeq/pvaeq/pndeq` rows are
  tautologies (proved under-determined GAMS-vs-GAMS: three runs, three
  parkings), while Python added its own CD-dual `pxeq` determinant — the
  full degenerate triple (`pva/pnd/px`) is now pinned at the reference's
  shock slice, replicating `gtap.holdfixed=1`.
- Removed the unfaithful `1e-8` lower-bound floor on quantity variables
  (GAMS bounds prices only): microscopic cells below the floor made the
  GAMS point infeasible in Python and blew up their paired CES prices.
- Multi-period gate solves now default to the same PATH options the GAMS
  reference bundles solve with (`crash_method none`, `nms_searchtype line`,
  `convergence_tolerance 1e-10`; `PATH_CAPI_OPTIONS` overrides win). With
  default options PATH's crash phase jumps basins even from an exact
  solution — this closed the long-open 15x10 pure "wrong-branch" debt
  (shock 89.8 → 100.0% @1%).
- `ytax[ft]/[fs]` variable inits aligned with the live `eq_ytax`
  (`Σftrv` / `−Σfbep`; `fs` was hardcoded 0).

## [0.5.1] — 2026-07-18

### Added
- PEP-1-1 v2.1 ported to Pyomo (`equilibria.templates.pep_pyomo`): NLP
  (IPOPT) and MCP (PATH) forms at 100% cell parity vs the GAMS CNS and
  GAMS-native MCP references, base + SIM1 export-tax shock (PR #25).
- PEP parity coverage matrix (`scripts/pep/pep_coverage_matrix.py`) with
  its generated docs page and CI sync gate.
- GTAP7 NLP-vs-NLP and MCP-vs-MCP per-stage fidelity gates
  (`test_gtap7_nlp_parity.py`, `test_gtap7_mcp_parity.py`) with
  NEOS-regenerated references (PR #24).
- GTAP altertax multi-period pipeline (base → check → shock) with the CI
  `.nl` parity gate extended to the check phase (PR #20).
- GTAP7 parity coverage matrix as single source of truth — declarative
  ROWS driving the pytest gates and the generated docs page (PR #21).
- GTAPAgg datasets registered (`gtap7_3x3` … `gtap7_15x10`, incl. the
  10r×15c consolidated GDX).
- equilibria-1.0 roadmap reconciled with real state (PR #27).

### Fixed
- Closed the GTAP7 shock-parity gap (PR #19) and reached 9x10 full NEOS
  parity (sluggish factors + NEOS compile fixes).
- Reverted the unfaithful WCO/RCO→1.0 normalization in the PEP
  calibration; closed xmodel phase-2/3 (PR #26).

## [0.5.0] — 2026-05-20

### Added
- RunGTAP welfare-parity engineering: shadow demand integrator + babel
  HAR writer wired into the GTAP welfare pipeline (PR #10).

## [0.4.0] — 2026-05-20

### Added
- Clean-room HAR writer (`babel.har`): `HarWriter` builder with L3/L5/L7
  record validation (PR #11).
- GTAP welfare decomposition + per-OS benchmarks page (PR #6).
- CGEBox altertax + welfare-decomposition port plans (PR #7).

## [0.3.0] — 2026-05-12

### Added
- GTAP Standard 7 template at **100% parity** (base + shock) vs the GAMS
  NEOS references for the 9x10 and NUS333 datasets.
- Native pure-Python HAR reader in `babel.har` (drops the `harpy3`
  dependency); bundled 9x10/NUS333 HAR datasets behind `load_bundled`.
- Public shock API: `apply_shock` parent + `apply_tariff_shock`.
- Sphinx + MyST + sphinx-gallery documentation site for Read the Docs,
  with MIP→SAM, PEP and GTAP quickstarts and a benchmarks page rendered
  from committed parity CSVs (dual NEOS/local reference + wall-time).
- `ytax(r,gy)` emitted with the 10 canonical GAMS tax streams (PR #3);
  postsim `pdp`/`pmp` recalc for alpha=0 cells.
- MIP→SAM pipeline closure in `sam_tools` (balanced `simple_mip` without
  xfail).

## [0.2.0] — 2026-03-08

### Added
- `simulations` runtime contract: mapping adapters, ieem/gtap/icio model
  adapters, multi-model wrappers, and CLI parity-runner coverage.

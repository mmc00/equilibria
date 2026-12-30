# templates/gtap6 specification

Last synced: 2026-12-26

## Purpose

Purdue's GTAP 6.2 (`data/gtap6/gempack_purdue62/gtap.tab`, a linearised GEMPACK
model) as an equilibria levels blocks template, in parity with its recorded
GEMSIM runs (MAR-274, second case of `gempack-to-blocks`).

## Scope

`src/equilibria/templates/gtap6/` (see `specs/areas.toml`). Out: the GTAP 7
templates (`templates/gtap`), the JAX backend (`port-to-jax`).

## Requirements

### Requirement: GTAP 6.2 from blocks in levels
Source: change gtap6-levels-template, ADR-0001, ADR-0011

`GTAP6(dataset=..., closure=...)` must build Purdue's GTAP 6.2 (`gtap.tab`) in
levels from blocks on Pyomo for `gtap6_3x3`, `gtap6_10x7` and `gtap6_20x41`
with no code change between datasets, with every base market price equal to 1,
and its recipe must run `base` (calibrate), `check` (replicate) and the shock
in `step` periods.

### Requirement: Closures std and unemp
Source: change gtap6-levels-template, `data/gtap6/gempack_purdue62/init.cmf`

The template must fix exactly the levels counterparts of the exogenous cells of
a run's `run.cmf` (the std list of `init.cmf`), apply its `swap` lines (unemp:
`pfactreal("UnSkLab","EU_28") = qo("UnSkLab","EU_28")`), reject any other
closure, and the system must be square in both closures with no Walras slack.

### Requirement: RORDELTA from the data
Source: change gtap6-rordelta-zero, MAR-290

The template must build RORGLOBAL and GLOBALINV in the form the dataset's RDLT
selects: with RDLT = 1 each region's expected rate of return follows the
global one; with RDLT = 0 each region's net investment `QCGDS - delta KB`
keeps its share of global net investment, and `rorg` is reported as the
NETINV-weighted Divisia of `rore`. Any other RDLT must raise.

### Requirement: Divisia rows walked along the shock
Source: change gtap6-levels-template, ADR-0006, ADR-0008

The numeraire `pfactwld`, the real wage `pfactreal` and the saving price
`psave` must be computed as chained (Tornqvist) increments over the step
periods of the shock, with a Richardson step over two path lengths; every other
Divisia variable of the TABLO must be a post-step over the same path.

### Requirement: Shocks read as GEMPACK writes them
Source: change gtap6-levels-template, ADR-0003

The shock of a run must be read from its `run.cmf` as GEMPACK percentages and
applied in the shock block to the step periods only, each instrument with its
kind (`tms`, `txs`, `aoall`, `qo`, `pfactwld` percent; `txs` reciprocal on the
fob price); a shock on an endogenous cell must raise.

### Requirement: Parity with GEMSIM in every cell
Source: change gtap6-levels-template, change gtap6-welfare-bound, ADR-0008, ADR-0009

Every compared cell with non-zero base data of every reported variable must
match the reference's `sl4dump.har` (percent changes on the `check` level,
`(change)` variables as ordinary changes, `(linear,change)` variables as path
sums) and `updated.har` (values), for every `gemsim` reference of the three
datasets, at the tolerance the maintainer sets after the measurement. A cell of the
EV or its decomposition (`EV`, `EV_ALT`, `CNT*`, `WEV`, `WEV_ALT`) must be within
1e-7 of its region's base income (the smaller one's in a cell of two regions).

### Requirement: GTAP 6.2 on the family backend
Source: change gtap6-jax, ADR-0011, ADR-0014

`GTAP6(backend="family")` must run every recipe of the template with no Pyomo
model, with the same fixed cells and active rows as the Pyomo single-period
model, and every recorded GEMSIM run of `gtap6_3x3` and `gtap6_10x7` must pass
the template's GEMSIM bounds and match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded GEMSIM run of `gtap6_20x41` must pass the GEMSIM bounds on the family
backend (local, `slow`). Pyomo must stay the default backend.

### Requirement: The updated database of a run
Source: change gtap6-updated-database, MAR-290

`gtap6.updated.write_updated_database` must write a database folder that
`load_gtap6` reads: the source folder's other files copied, and its
`basedata.har` with the given headers replaced (reshaped to the stored
header) and every other header copied; a value that names no header, or has
another number of cells, must raise. The 24 value headers read off a solved
state must be the ones the parity compares against GEMPACK's `updated.har`.

### Requirement: A wrong base does not load
Source: MAR-330, change gtap6-load-time-data-checks

`load_gtap6` must raise one `ValueError` that names the file and lists every problem it
finds in it, before any calibration, when a set is missing or empty or a margin is not a
good; when a header the model needs is missing, has another size or other labels than
`sets.har`, is not a number, or has a sign it cannot have; or when an identity of the flows
is off by more than 0.01 % of the account and more than 1,000 dollars. The identities are
imports and their uses, cif and fob values, transport margins, and a region's saving,
depreciation and imports against its investment and exports. For each one, the message
must give the worst cell, both sides and the gap.

- WHEN a base recorded in `data/gtap6/`, or the updated base of a recorded GEMPACK run, is
  loaded THEN it passes.
- WHEN one flow of an identity is 1 % off THEN the load fails and names the account and
  the cell.
- WHEN a flow is wrong only before or after tax THEN it loads, at another tax rate; so
  does a wrong domestic sale, because the base has no value of output to compare with.

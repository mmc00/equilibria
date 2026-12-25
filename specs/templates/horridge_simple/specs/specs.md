# templates/horridge_simple specification

Last synced: 2026-12-25

## Purpose

Horridge and Pearson's SIMPLE CGE model (GEMPACK TABLO) as a levels blocks
template that matches the recorded GEMSIM runs.

## Scope

`src/equilibria/templates/horridge_simple/` (see `specs/areas.toml`). The shared
blocks it uses belong to their own areas.

## Requirements

### Requirement: SIMPLE from blocks in levels
Source: change simple-levels-template, ADR-0001, ADR-0011

`HorridgeSimple(dataset=..., closure=...)` must build Horridge and Pearson's
SIMPLE in levels from blocks on Pyomo for `horridge_simple`,
`horridge_simple_d050` and `horridge_simple_d100` with no code change between
datasets, with every base price equal to 1, and its recipe must run `base`
(calibrate), `check` (replicate) and `shock`.

### Requirement: A SIMPLE base with wrong data does not load
Source: MAR-330, change simple-load-time-data-checks

`load_simple` must raise one `ValueError` that names the file and what is wrong in it: when
the header SEC, USE, FACT or SIG is missing; when a sector is repeated or the labels are not
the ones of the model, in its order; when a value is negative or not a number; when a sector
has no costs; when an import is exported; and when the costs and the domestic sales of a
sector differ by 0.001 or more, the assertion of `simple.tab`.

- WHEN one of the three bases is loaded THEN it passes.
- WHEN one cell of USE or FACT is wrong THEN the load fails and names the sector, with its
  costs, its sales and the gap.
- WHEN a wrong elasticity is a number and is not negative THEN it loads: there is nothing to
  compare it with.

### Requirement: Closures fixcap and mobcap
Source: change simple-levels-template, `data/horridge_simple/fixcap.cmf`, `mobcap.cmf`

The template must fix exactly the levels counterparts of the GEMPACK exogenous
variables of `mobcap.cmf`, and for `fixcap` apply its two `swap` lines; the
system must be square in both closures, with `PHI` as the numeraire.

### Requirement: Shocks read as GEMPACK writes them
Source: change simple-levels-template, ADR-0003

The shock of a run must be read from its `run.cmf` as GEMPACK percentages and
applied in the shock block to the `shock` period only, each instrument with its
kind (`afac` reciprocal on the CES shifter; `pfimp`, `fqexp`, `ftot` percent).

### Requirement: Parity with GEMSIM in every cell
Source: change simple-levels-template, ADR-0008, ADR-0009

Every non-zero-base cell of every compared variable must match the reference's
`sl4dump.har` (percent changes applied to the `check` level; `delB` as an
ordinary change) and `updated.har` (values), for every `gemsim` reference of
the three datasets, at the tolerance the maintainer sets after the measurement.

# templates/gtapcour specification

Last synced: 2026-12-06

## Purpose

RunGTAP 3.75's GTAPCOUR (`data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab`,
GTAP 6.1 with a Cournot oligopoly, increasing returns and entry) as an
equilibria levels blocks template on gtap6's blocks, in parity with its
recorded GEMSIM runs (MAR-274), and the shared imperfect-competition blocks it
introduces.

## Scope

`src/equilibria/templates/gtapcour/` and `src/equilibria/blocks/competition/`
(see `specs/areas.toml`). Out: GTAP 6.2 (`templates/gtap6`), the GTAP 7
templates (`templates/gtap`), the JAX backend (`port-to-jax`), GTAPTP14
(`data/gtaptp14`, not ported).

## Requirements

### Requirement: GTAPCOUR from blocks in levels
Source: change gtapcour-levels-template, ADR-0001, ADR-0004, ADR-0011

`Gtapcour(dataset="gtapcour_28x3", closure=...)` must build RunGTAP's GTAPCOUR
(`gtapcour.tab`) in levels from gtap6's blocks on Pyomo, with every base market
price equal to 1, the supply price of each oligopoly cell replaced by
`@overwrite` (`PS AC_MARKUP = TO PM`), and Morocco's oligopoly output tax
calibrated as `TO0 = AC_MARKUP0 VOA/VOM`, every GTAPCOUR row exact at the
base point (only gtap6's rows carry the HAR's float32 noise); its recipe must
run `base` (calibrate), `check` (replicate) and the shock in `step` periods.

### Requirement: A shared Cournot block
Source: change gtapcour-levels-template, ADR-0001, ADR-0005

`equilibria.blocks` must provide a `Cournot` block over an owner set of sector
and region cells, with firms, output per firm, scale economies, the markups
over average and marginal cost, the entry rule and the conjectural variation in
levels, that takes the output quantity, the perceived demand elasticity and the
productivity shifter as variables named by the template, holds at base on
GTAPCOUR and on a non-GTAP owner set, and raises on a shock to `OSCALE` or
`MKUPSLACK`.

### Requirement: The six recorded closures
Source: change gtapcour-levels-template, `data/gtapcour/gtapcour_shocks/`

The template must fix exactly the levels counterparts of the exogenous cells of
a run's `run.cmf` for the closures enfenr, enfetr, enuntr, nefenr, nefetr and
neuntr (entry or no entry, full employment or unemployment, no tax replacement
or tax replacement through `del_ttaxr`), reject any other closure, and the
system must be square in every closure with no Walras slack.

### Requirement: Command files with xset and xsubset
Source: change gtapcour-levels-template

The shared GEMPACK Command-file reader must expand the sets a run defines with
`xset` and `xsubset` lines, set differences and the TABLO's data-defined sets
when it reads exogenous lists and shocks, and SIMPLE's and gtap6's Command
files must read as before.

### Requirement: Parity with GEMSIM in every GTAPCOUR run
Source: change gtapcour-levels-template, ADR-0008, ADR-0009

Every compared cell with non-zero base data of every reported variable must
match the reference's `sl4dump.har` and `updated.har` for the 17 `gemsim`
runs of `gtapcour_28x3` (the five FTA runs against RunGTAP's gtapcour.exe at
Gragg 40-80-120), at the maintainer's tolerance (2026-12-05, measurement.md):
a percent or Divisia cell within 1e-5 of its level (1 + x/100), or within
1e-4 points below -90 %; an updated.har value within 1e-5 relative; (change)
and (linear,change) variables reported with no bound. The one exception,
qiw(sgp,MOR) in the five FTA runs at 1.5e-3 points, holds on Pyomo only: the
JAX port must walk those runs in 16/32 steps and drop it. The parity map must
go by header name and map the truncated `CNTtech_*` headers by shape.

### Requirement: GTAPCOUR on the family backend
Source: change gtapcour-jax, ADR-0011, ADR-0014

`Gtapcour(backend="family")` must run every recipe of the template with no
Pyomo model, with the same fixed cells and active rows as the Pyomo
single-period model, and must match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded run of `gtapcour_28x3` must pass the parity tolerance on the family
backend with no cell exception, the five FTA runs walked in 16/32 steps.
Pyomo must stay the default backend.

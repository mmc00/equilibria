# templates/gtapcour specification

Last synced: 2026-12-08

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
Source: change gtapcour-levels-template, change gtapcour-private-data, `data/gtapcour/gtapcour_shocks/`

The template must fix exactly the levels counterparts of the exogenous cells of
a run's `run.cmf` for the closures enfenr, enfetr, enuntr, nefenr, nefetr and
neuntr (entry or no entry, full employment or unemployment, no tax replacement
or tax replacement through `del_ttaxr`), reject any other closure name (a
closure read from a Command file is not a name), and the system must be square
in every closure with no Walras slack.

### Requirement: Command files with xset and xsubset
Source: change gtapcour-levels-template, change gtapcour-private-data

The shared GEMPACK Command-file reader must expand the sets a run defines with
`xset` and `xsubset` lines, set differences and the TABLO's data-defined sets
when it reads exogenous lists and shocks, must read a shock whose values come
from a HAR file (`shock v(args) = file f header "h";`, the array shaped as the
shocked cells, the path relative to the Command file), and SIMPLE's, gtap6's
and GTAPCOUR's Command files must read as before.

### Requirement: Parity with GEMSIM in every GTAPCOUR run
Source: change gtapcour-levels-template, change gtapcour-hermite-path, ADR-0008, ADR-0009

Every compared cell with non-zero base data of every reported variable must
match the reference's `sl4dump.har` and `updated.har` for the 17 `gemsim`
runs of `gtapcour_28x3` (the five FTA runs against RunGTAP's gtapcour.exe at
Gragg 40-80-120), at the maintainer's tolerance (2026-12-05, measurement.md):
a percent or Divisia cell within 1e-5 of its level (1 + x/100), or within
1e-4 points below -90 %; an updated.har value within 1e-5 relative; (change)
and (linear,change) variables reported with no bound. The one exception,
qiw(sgp,MOR) in the five FTA runs at 1.5e-3 points, holds on Pyomo only: the
JAX port must walk every run as a Hermite path and drop it. The parity map must
go by header name and map the truncated `CNTtech_*` headers by shape.

### Requirement: GTAPCOUR on the family backend
Source: change gtapcour-jax, change gtapcour-hermite-path, ADR-0011, ADR-0014

`Gtapcour(backend="family")` must run every recipe of the template with no
Pyomo model, with the same fixed cells and active rows as the Pyomo
single-period model, and must match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded run of `gtapcour_28x3` must pass the parity tolerance on the family
backend with no cell exception, walked as a Hermite path of 8 nodes.
Pyomo must stay the default backend.

### Requirement: A GTAPCOUR database from a private folder
Source: change gtapcour-private-data, MAR-290

`load_gtapcour` must accept a folder path as well as a dataset name, and read
the same files from it (`sets.har`, `basedata.har`, `default.prm`) with the
same checks. A test on private data must read its root from
`EQUILIBRIA_COMEX_DATA` and skip, never fail, when the variable is unset or
the case folder is missing. No file from that folder may be copied under the
repo.

### Requirement: A closure read from a Command file
Source: change gtapcour-private-data

The template must accept, besides the six named closures, the closure of a
Command file: its exogenous cells after its swaps, as the shared reader
returns them. The system must be square with no Walras slack, and a closure
that is not square must raise with its count of free variables and rows.

### Requirement: Private parity on Turkey pond_a
Source: change gtapcour-private-data, ADR-0008

When `EQUILIBRIA_COMEX_DATA` holds the case, `pond_a` on the family backend
must reproduce its base and match comex's run of its own Command file at
Gragg 2-4-6 with 12 subintervals in every compared cell, at the levels rule of
the parity requirement (a percent cell within 1e-5 of its level). The gap
between comex's 8- and 12-subinterval runs must be measured and recorded as
GEMPACK's error. Two rules hold for this case only (maintainer, 2026-12-08): the
Milk route CRI->TUR is held to the distance of GEMPACK's order-4 limit from its
12-subinterval run (1.1 points, 2.8e-5 relative on the values), and a CVR cell
below 1e-4 in the base data is a zero and is not compared. The test must be marked so CI never selects it.

### Requirement: A Hermite shock path on the family backend
Source: change gtapcour-hermite-path, ADR-0006, ADR-0008

On the family backend a GTAPCOUR run must walk its shock in N nodes (8 unless
given; fewer than 5 must raise), each node started from a quadratic extrapolation
of the nodes before it and solved with row sizes taken at the first solve. The
derivative along the path at each node must come from the nodes (five-point
differences), the path between nodes must be the cubic Hermite interpolation of
the nodes and their derivatives, the in-solve Divisia levels (`pfactwld`, `ppriv`,
`psave`) must be integrated again along it, and every reported variable must be
computed on it and combined by Romberg. The model variables at the end of the path
must be those of the last node.

## ADDED Requirements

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

## MODIFIED Requirements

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

## REMOVED Requirements

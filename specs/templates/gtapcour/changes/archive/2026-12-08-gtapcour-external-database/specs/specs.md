## ADDED Requirements

### Requirement: A GTAPCOUR database from a folder
Source: change gtapcour-external-database, MAR-290

`load_gtapcour` must accept a folder path as well as a dataset name, and read
the same files from it (`sets.har`, `basedata.har`, `default.prm`) with the
same checks.

### Requirement: A closure read from a Command file
Source: change gtapcour-external-database

The template must accept, besides the six named closures, the closure of a
Command file: its exogenous cells after its swaps, as the shared reader
returns them. The system must be square with no Walras slack, and a closure
that is not square must raise with its count of free variables and rows.

## MODIFIED Requirements

### Requirement: The six recorded closures
Source: change gtapcour-levels-template, change gtapcour-external-database, `data/gtapcour/gtapcour_shocks/`

The template must fix exactly the levels counterparts of the exogenous cells of
a run's `run.cmf` for the closures enfenr, enfetr, enuntr, nefenr, nefetr and
neuntr (entry or no entry, full employment or unemployment, no tax replacement
or tax replacement through `del_ttaxr`), reject any other closure name (a
closure read from a Command file is not a name), and the system must be square
in every closure with no Walras slack.

### Requirement: Command files with xset and xsubset
Source: change gtapcour-levels-template, change gtapcour-external-database

The shared GEMPACK Command-file reader must expand the sets a run defines with
`xset` and `xsubset` lines, set differences and the TABLO's data-defined sets
when it reads exogenous lists and shocks, must read a shock whose values come
from a HAR file (`shock v(args) = file f header "h";`, the array shaped as the
shocked cells, the path relative to the Command file), and SIMPLE's, gtap6's
and GTAPCOUR's Command files must read as before.

## REMOVED Requirements

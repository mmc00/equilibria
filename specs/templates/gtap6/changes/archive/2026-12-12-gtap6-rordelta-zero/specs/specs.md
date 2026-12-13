## ADDED Requirements

### Requirement: RORDELTA from the data
Source: change gtap6-rordelta-zero, MAR-290

The template must build RORGLOBAL and GLOBALINV in the form the dataset's RDLT
selects: with RDLT = 1 each region's expected rate of return follows the
global one; with RDLT = 0 each region's net investment `QCGDS - delta KB`
keeps its share of global net investment, and `rorg` is reported as the
NETINV-weighted Divisia of `rore`. Any other RDLT must raise.

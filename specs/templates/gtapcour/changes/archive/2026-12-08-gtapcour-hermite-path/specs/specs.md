## ADDED Requirements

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

## MODIFIED Requirements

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

## REMOVED Requirements

# Delta for templates/pep

## ADDED Requirements

### Requirement: PEP matches GAMS in every cell
Source: MAR-305, tests against the recorded GAMS results

The MCP form must match PEP-1-1 solved as an MCP in GAMS, in the base and with the export
tax cut by 25 %, in every variable cell but `LEON` (the Walras slack) and the world prices
and tax rates that GAMS fixes. The tests read the results recorded in `data/pep/pep2/`, so
they run on every pull request.

- WHEN a cell differs by more than 1e-6, relative, THEN the test fails and names it.
- WHEN a GAMS variable has no cell in the Pyomo model THEN the test fails.
- WHEN PATH stops with an equation open by more than 1e-4 THEN the solve is reported as not
  converged, whatever PATH says.

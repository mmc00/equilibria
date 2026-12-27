# templates/pep specification

Last synced: 2026-12-27

## Purpose

The PEP 1-1 standard model (Decaluwe, Lemelin, Robichaud and Maisonnave), calibrated from a
SAM and the elasticities of `VAL_PAR`.

## Scope

The code prefixes listed under `templates/pep` in `specs/areas.toml`. Reading the SAM file
is in `data`; the equation blocks are in `blocks`.

## Requirements

### Requirement: A PEP model does not calibrate on a wrong SAM
Source: MAR-330, change pep-load-time-data-checks

Every PEP calibrator, from Excel or GDX, must raise one `ValueError` that names the file
and what is wrong in it, before any calibration: when no SAM can be read; when the
government, the rest of the world, savings, or all the accounts of labor, capital, sectors
or goods are missing; when the SAM has a category the model does not read, or an account
that is not in the sets the model uses; when a flow that cannot be negative is; and when
the row and column totals of an account differ by more than 0.01 % of the account. For an
account that does not balance, the message must give both totals and the gap, and the cell
to look at when one cell explains it.

- WHEN PEP's SAM V2.0, or the repaired SAM of Costa Rica, is loaded THEN it passes and
  gives the same calibration as before.
- WHEN one cell is 1 % off THEN the load fails and names its two accounts and the cell.
- WHEN the SAM has sectors of its own and the calibrator is not a dynamic one THEN the load
  fails and names them; before, they were read as zero.
- WHEN a raw SAM is read to be balanced (`load_sam_grid`) or audited (`run_sam_qa_from_file`)
  THEN it loads.
- WHEN a wrong cell keeps every account in balance THEN it loads: the SAM has nothing to
  compare it with.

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

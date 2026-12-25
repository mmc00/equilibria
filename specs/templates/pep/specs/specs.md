# templates/pep specification

Last synced: 2026-12-24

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

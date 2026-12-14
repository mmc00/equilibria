# GTAPCOUR in consecutive periods design

## Context

`gtapcour_10x10` has six gtapcour.exe records (`data/gtapcour_datasets/`),
each one shock from `basedata.har`. Each record keeps `updated.har`, the data
at the end of its shock. A record hashes its tools folder as an input, so the
period-2 tools cannot be added to `data/gtapcour_datasets/` without making the
twelve existing records stale.

## Approach

Recording. `data/gtapcour_periods/tools/make_cmf.py` writes
`cmf/gtapcour_10x10/ft<closure>_prod.cmf`: the productivity .cmf of
`gtapcour_datasets` (same closure, settings and shock) with
`file gtapdata = updated.har;`. `record_vm.py` sends `sets.har`,
`default.prm` and period 1's `gempack_ft<closure>/updated.har` to the VM with
`gtapcour_rungtap`'s unchanged `rungtap_vm_job.py`, and records the run in
`data/gtapcour/gtapcour_10x10/gempack_ft<closure>_prod/` with the variant
`experiment: ft<closure>_prod` and the period-1 folder as an input. Period 1
is not recorded again: the chain reads the record that the single-shock
parity already checks.

Template. As GEMPACK: period 1 writes its database and period 2 is
calibrated again on it. `gtap6.updated` (change gtap6-updated-database)
writes the 24 value headers, read off the end of the run as the parity
already reads them; `gtapcour.periods.next_database` adds `CVR` and `SCAL`
(the levels of `CV` and `SCALE`, which `gtapcour.tab` updates), and
`chain_run` runs the second Command file on that folder with `hermite_run`.
Measured at 6fd86c50+ (2026-12-13): period 2 on gtapcour.exe's own period-1
data, and on ours, is within the parity tolerance in every cell of both
closures (worst percent cell 8e-8 relative, worst value 3.0e-6); our
period-1 database is within 3.1e-6 of gtapcour.exe's.

## Alternatives considered

- Recording period 1 again inside the chain: two copies of the same run;
  rejected.
- Editing `data/gtapcour_datasets/tools/`: makes its twelve records stale.
- Period 2 from period 1's solution in the same model, with no database
  written: not measured. It is not GEMPACK's mechanism (which updates `CVR`
  and `SCAL` with the data and calibrates again), and the recalibration
  already matches.
- ALTERTAX's `family/altertax/updated.py`: it writes GTAP 7's 33 headers;
  GTAP 6 has other headers.

## Verification

`tests/family/test_gtapcour_periods_parity.py`: the period-1 database
against gtapcour.exe's `updated.har`, and both chains at the `gtapcour_28x3`
tolerance (enfenr in PR CI, nefenr `slow`);
`tests/templates/gtap6/test_gtap6_updated.py` for the writer.

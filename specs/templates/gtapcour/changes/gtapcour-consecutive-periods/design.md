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

Template. To be settled once the references exist: period 2 starts either
from the template's own period-1 solution or from period 1's updated data
loaded as a database (`load_gtapcour` takes a folder). GEMPACK updates CVR
and SCAL with the data, so the choice is measured against the record, not
assumed.

## Alternatives considered

- Recording period 1 again inside the chain: two copies of the same run;
  rejected.
- Editing `data/gtapcour_datasets/tools/`: makes its twelve records stale.

## Verification

Period-2 parity tests on the family backend against both records, at the
`gtapcour_28x3` tolerance, in the slow GTAPCOUR group.

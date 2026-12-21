# Free GTAP 10A datasets, PR 6 (20x41) Implementation Plan

**Goal:** Replace `gtap6_20x41` and `gtap7_20x41` with their GTAP 10A aggregations on
the new 20x41 mapping, re-record every reference that can be made without a GEMPACK
licence, re-make the Pyomo photo and every golden that reads 20x41, re-measure every
pin, and leave no GTAP 11 content in the repository's working tree. Issue MAR-358
(child of MAR-326); the last size.

**Recipe:** `plan-pr5-15x10.md` and the earlier plans, with the tools PR 1 added,
used unchanged. Global constraints, review focus and decisions D1–D9 of the PR 1 plan
and `design.md` apply, and so do the rulings of PR 4 and PR 5 (scan by margin over a
control set; a test whose premise no longer holds keeps a real or planted case).

## The maintainer's decision for 20x41 (2026-12-21)

RunGTAP without a licence cannot run 20x41 (300,000 reals at most; the model needs
2.86M). **20x41 is compared with GAMS only (local and NEOS); it has no GEMPACK
reference on GTAP 10A.** Consequences:

- Every `gempack_*`, `gemsim_*` and `sltoht_*` folder of `gtap7_20x41` and the twelve
  `gemsim_*` folders of `gtap6_20x41` go and are not re-recorded. `gtap6_20x41`
  becomes data only, as `gtap6_15x10`.
- A test case that compares 20x41 with GEMPACK or GEMSIM goes with its reference.
  Each removal is listed (test, what it checked, which smaller dataset still checks
  the same thing) in the ledger and the PR. A case whose check can move to a GAMS
  reference of 20x41 moves instead of going.

## What 20x41 has (measured at `ee35f2c5`)

- `gtap6_20x41`: base + 12 `gemsim_*` (10 runs and two tariff runs at 20-40-60).
- `gtap7_20x41`: base + 2 GAMS NLP (`gams_nlp_gtap_ifsub1_fbep-{header,zero}`),
  14 `gempack_*`, 2 `gemsim_levels6_*`, 1 `sltoht_*`, `equilibria_pyomo-photo_tol_today`.
- Outside: `tests/babel/har/golden/gtap6_20x41_basedata.json` (a golden of GTAP 11
  data), `data/gtap6_shocks/cmf/gtap6_20x41/` (GTAP 11 cells), about 66 test files and
  `.github/workflows/windows-20x41-diagnostic.yml` naming 20x41.
- 20x41 runs only on the Mac (it starves CI runners); its tests are `slow`. A Pyomo
  run of it is past 3 minutes: the photo (about 15 min with MUMPS) is the approved
  exception (`EQUILIBRIA_ALLOW_LARGE_PYOMO=1`); everything else is measured on JAX.
- The raw aggregation `~/datos/gtap10_aggs/out/20x41` was made with the old mapping
  and is stale.

## Tasks

1. **This plan** (commit `docs(specs): plan for MAR-358, PR 6 of MAR-326, the 20x41 datasets`).
2. **Re-aggregation on the VM.** `data/gtap10/tools/make_maphar.py` for the 20x41
   mapping, then `runagg_vm_job.py --size 20x41`, alone on the VM. `check_slug`; the
   region list must match `data/gtap10/gtap10_20x41.agg`.
3. **Bases.** `git rm` every result folder of both datasets; `build_bases.py`; both
   `source.yaml`.
4. **GAMS references.** Every job `regenerate_gams.py` lists for `gtap7_20x41`, local
   and on NEOS (each MCP phase must end with model status 1). Report job count and
   wall time before starting a run longer than 30 minutes.
5. **Photo and goldens.** `regen_photos.py --dataset gtap7_20x41` (the approved Pyomo
   exception); `gtap6_20x41_basedata.json` and every other golden or snapshot whose
   20x41 content changes, with the command its test documents.
6. **Tests and pins.** Remove or move the GEMPACK/GEMSIM 20x41 cases as above; run the
   20x41 suites (JAX in the MUMPS env, GAMS with `gdxdump` on the PATH, `slow`
   included, never a Pyomo solve but the photo); re-measure every data pin (old -> new
   in the commit message); stop on any gap past a bound, or if
   `test_rows_at_base` needs more than 3e-6 (the maintainer decides).
7. **D8 scan.** `test_20x41_has_no_gtap11` with an empty result; `20x41` in `SWAPPED`.
8. **Docs and gates.** Pages that quote 20x41 GEMPACK results through their scripts
   (the gtap6 parity matrix loses its 20x41 rows); `pytest -m "not gams" -n 6`, the
   family suite in the MUMPS env, and the GTAP gates GREEN at the final clean commit.

A progress ledger with every ruling is kept at
`.superpowers/sdd/plan-pr6-20x41/progress.md` (not committed).

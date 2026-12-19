# Free GTAP 10A datasets, PR 4 (10x7) Implementation Plan

**Goal:** Replace `gtap6_10x7` and `gtap7_10x7` with their GTAP 10A aggregations,
re-record every reference of both, re-make every equilibria record and golden that
reads 10x7, re-measure every pin, and leave no GTAP 11 content for 10x7. Issue
MAR-356 (child of MAR-326).

**Recipe:** `plan-pr3-5x5.md` for `gtap7`, and `plan-pr1-3x3.md` for what 5x5 did
not have (the `gtap6` CORRSENS references, a Pyomo photo, a family golden). The tools
PR 1 added are used unchanged (`data/gtap10`, `data/gtap6_rungtap`,
`data/gtap7_rungtap`, `scripts/data/scan_gtap_release.py` with `MIN_HITS = 3`). No
tool folder that a record hashes is edited. Global constraints, review focus and
decisions D1–D9 of the PR 1 plan and `design.md` apply unchanged.

## What 10x7 has (measured at `4db6f99f`)

- `gtap6_10x7`: the base and 10 `gemsim_*` references (5 experiments × std/unemp),
  as `gtap6_3x3`; `COUNTS["gtap6_10x7"] = (22536, 676)` in
  `tests/templates/gtap6/test_gtap6_parity.py`.
- `gtap7_10x7`: 36 references, the same set as 5x5 (20 GAMS: 4 `.nl`, 8 NLP local,
  8 MCP on NEOS; 13 `gempack`; 2 `gemsim` levels6; 1 `sltoht`), plus two equilibria
  records: `equilibria_pyomo-photo_tol_today` (`scripts/family/regen_photos.py`) and
  `equilibria_settled_seed` (the calibrate_base seed, read by
  `src/equilibria/blocks/gtap/seed_cache.py`).
- Outside the two folders: `tests/family/golden/ifsub_closure_gtap7_10x7.npz`; the
  capFlex risk oracle; `scripts/gtap/_parity_datasets.py` and `coverage_matrix.py`
  rows; the family suites that list 10x7 (`tests/family/_data.py`,
  `test_altertax_rungtap.py`, `test_calibrate_arrays.py`, `test_aot_cache.py`).
- Same element names in the GTAP 10A aggregation (`data/gtap10/gtap10_10x7.agg`).

## Tasks

1. **This plan** (commit `docs(specs): plan for MAR-356, PR 4 of MAR-326, the 10x7 datasets`).
2. **Bases.** Check `~/datos/gtap10_aggs/out/10x7` with `build_bases.check_slug`
   (re-run `runagg_vm_job.py --size 10x7` only if stale). `git rm` every result
   folder of both datasets, run `build_bases.py` into both folders, record both
   `source.yaml` with `write_source.py --kind data --no-run` as for 5x5.
3. **gtap6 references.** `data/gtap6_rungtap/tools/regenerate.py --dataset
   gtap6_10x7` (10 CORRSENS jobs), alone on the VM. Then
   `pytest tests/templates/gtap6 -k 10x7`; update `COUNTS["gtap6_10x7"]` to the
   measured `(compared, excluded)`.
4. **gtap7 GEMPACK references.** `data/gtap7_rungtap/tools/regenerate.py --dataset
   gtap7_10x7 --from d2548cad`, alone on the VM and with no local GAMS job running
   (16 jobs). Then `test_gtap7_gempack_parity.py`, `tests/compare` and the levels
   tests on 10x7.
5. **GAMS references.** `regenerate_gams.py --datasets gtap7_10x7 --where local`
   (12 jobs) and `--where neos` (8 MCP jobs). Each MCP phase ends with model status 1.
6. **Equilibria records and golden.** Re-make the photo with
   `scripts/family/regen_photos.py --dataset gtap7_10x7` (core camera, MAR-218), the
   settled seed with the command its tests document, and
   `ifsub_closure_gtap7_10x7.npz` with the command its test documents. Each is the
   core held to itself on the new base, as for 3x3.
7. **Pins.** Run every suite that names 10x7 (GAMS ones with `gdxdump` on the PATH;
   family ones in the MUMPS env), re-measure every data value that moved (old -> new
   in the commit message), and stop on any gap past a stated tolerance (parity
   cascade first, D7). If `test_gtap6_calibration::test_rows_at_base` needs more than
   its 3e-6 bound, stop and ask the maintainer (he asked to decide larger sizes).
8. **D8 scan.** `test_10x7_has_no_gtap11` with an empty expected result; `10x7` in
   `SWAPPED` of `tests/data/test_gtap10_bases.py`.
9. **Docs and gates.** Measured docs that quote 10x7 numbers through their scripts
   or the gates; `uv run pytest -m "not gams"`, `pytest -m gams -k 10x7`, and
   `scripts/gtap/run_parity_gates.py` GREEN at the final clean commit. No push, no PR.

A progress ledger with every ruling is kept at
`.superpowers/sdd/plan-pr4-10x7/progress.md` (not committed).

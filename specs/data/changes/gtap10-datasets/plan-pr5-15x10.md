# Free GTAP 10A datasets, PR 5 (15x10) Implementation Plan

**Goal:** Replace `gtap6_15x10` and `gtap7_15x10` with their GTAP 10A aggregations,
re-record every reference of `gtap7_15x10`, re-make its Pyomo photo, re-measure every
pin, and leave no GTAP 11 content for 15x10. Issue MAR-357 (child of MAR-326).

**Recipe:** `plan-pr4-10x7.md` and `plan-pr3-5x5.md`, with the tools PR 1 added, used
unchanged. No tool folder that a record hashes is edited. Global constraints, review
focus and decisions D1–D9 of the PR 1 plan and `design.md` apply unchanged, and so do
the rulings of PR 4 (scan `MIN_HITS = 30`; a test whose premise no longer holds on the
new data keeps a real or planted case, never just loses it).

## What 15x10 has (measured at `5b0299c5`)

- `gtap6_15x10`: data only (no references).
- `gtap7_15x10`: 36 references, the same set as 10x7 (20 GAMS: 4 `.nl`, 8 NLP local,
  8 MCP on NEOS; 13 `gempack`; 2 `gemsim` levels6; 1 `sltoht`), plus
  `equilibria_pyomo-photo_tol_today` (`scripts/family/regen_photos.py`, 0.6 min).
  No settled seed and no ifSUB golden.
- 15x10 is a slow dataset (ADR-0014): a Pyomo solve of it is past 3 minutes, so its
  parity is measured on JAX (`backend="family"`), and the slow-Pyomo hook blocks any
  command that names it. Prefix `EQUILIBRIA_ALLOW_LARGE_PYOMO=1` only on commands that
  do not solve on Pyomo (git, file moves, GAMS, VM jobs, the photo camera).
- The GTAP 11 MCP references needed a tight `path.opt` and one ifSUB=1 run did not
  fully converge (`scripts/gtap/coverage_matrix.py` notes). The new runs must end with
  model status 1 in every phase; if one does not, stop and report.
- Outside the two folders: the capFlex risk oracle (if it lists 15x10), the
  `scripts/gtap` dataset and coverage rows, the 15x10 case of
  `test_header_bundle_zeroes_ftrv_where_only_subsidised` (a GTAP 11 cell), and about
  100 files under `tests src scripts docs` that name 15x10.

## Tasks

1. **This plan** (commit `docs(specs): plan for MAR-357, PR 5 of MAR-326, the 15x10 datasets`).
2. **Bases.** Check `~/datos/gtap10_aggs/out/15x10` with `build_bases.check_slug`;
   `git rm` every result folder; `build_bases.py` into both folders; both `source.yaml`.
3. **GEMPACK references.** `data/gtap7_rungtap/tools/regenerate.py --dataset
   gtap7_15x10 --from d2548cad`, alone on the VM, no local GAMS (16 jobs). Then the
   GEMPACK parity and levels tests of 15x10 on JAX.
4. **GAMS references.** `regenerate_gams.py --datasets gtap7_15x10 --where local`
   (12 jobs) then `--where neos` (8 MCP jobs). Every MCP phase ends with model status 1.
5. **Photo.** `scripts/family/regen_photos.py --dataset gtap7_15x10` (core camera).
6. **Pins.** Run every suite that names 15x10 (GAMS ones with `gdxdump` on the PATH;
   family ones in the MUMPS env; Pyomo-only 15x10 tests are `slow` and stay off),
   re-measure every data value that moved (old -> new in the commit message), and stop
   on any gap past a stated tolerance or bound (parity cascade first, D7). The FTRV
   15x10 case: point it at a real GTAP 10A cell if one exists, or drop it (the planted
   case of PR 4 covers the behaviour).
7. **D8 scan.** `test_15x10_has_no_gtap11` with an empty result; `15x10` in `SWAPPED`.
8. **Docs and gates.** Measured docs that quote 15x10 numbers through their scripts or
   the gates; `uv run pytest -m "not gams" -n 6`, the family suite in the MUMPS env,
   and `scripts/gtap/run_parity_gates.py` GREEN at the final clean commit. No push, no PR.

A progress ledger with every ruling is kept at
`.superpowers/sdd/plan-pr5-15x10/progress.md` (not committed).

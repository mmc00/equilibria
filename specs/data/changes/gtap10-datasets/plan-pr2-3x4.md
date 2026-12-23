# Free GTAP 10A datasets, PR 2 (3x4) Implementation Plan

**Goal:** Replace `gtap6_3x4` and `gtap7_3x4` with their GTAP 10A aggregations,
re-record every reference of `gtap7_3x4`, re-measure every pin, and leave no GTAP 11
content for 3x4. Issue MAR-354 (child of MAR-326).

**Recipe:** `plan-pr1-3x3.md`, with the tools PR 1 added (`data/gtap10`,
`data/gtap7_rungtap`, `scripts/data/scan_gtap_release.py`). No tool folder that a
record hashes is edited. Global constraints, review focus and decisions D1–D9 of
the PR 1 plan and `design.md` apply unchanged.

## What 3x4 has (measured at `51dc13e7`)

- `gtap6_3x4`: data only (no references, design "left to the builder").
- `gtap7_3x4`: 36 records: 20 GAMS (4 `.nl`, 8 NLP local, 8 MCP on NEOS: the
  local PATH licence stops at 1000 rows), 13 `gempack` (11 matrix, 2 altertax),
  2 `gemsim` levels6, 1 `sltoht`. No `equilibria_*`, Julia or sample folders.
- No golden, GDX specimen or `*_main.json*` names 3x4 (`git grep`, `zcat`).
- The regions are the same names (USA, EU_28, EGY, ROW); EGY is the dissaver of
  `test_gtap_blocks_rsav_seed.py`, which must be re-checked on the new data.

## Tasks

1. **This plan** (commit `docs(specs): plan for MAR-354, PR 2 of MAR-326, the 3x4 datasets`).
2. **Bases.** Check `~/datos/gtap10_aggs/out/3x4` with `build_bases.check_slug`
   (re-run `runagg_vm_job.py --size 3x4` only if stale). `git rm` the 36 result
   folders, run `build_bases.py` into both folders, record both `source.yaml`
   with `write_source.py --kind data --no-run` as for 3x3 (D1 licence text, raw
   files as `--external`).
3. **GEMPACK references.** `data/gtap7_rungtap/tools/regenerate.py --dataset
   gtap7_3x4 --from d2548cad`: 11 matrix, 2 altertax, 2 levels6, 1 sltoht.
   Then `test_gtap7_gempack_parity.py`, `tests/compare` and the levels tests on 3x4.
4. **GAMS references.** `data/gtap7/gams/tools/regenerate_gams.py --datasets
   gtap7_3x4 --where local` (12 jobs, GAMS 53.5) and `--where neos` (8 MCP jobs).
   Each MCP phase must end with model status 1.
5. **Pins.** Run the suites that name 3x4 (`git grep 3x4 tests src scripts`),
   re-measure every data value that moved (old -> new in the commit message), and
   stop on any gap past a stated tolerance (parity cascade first, D7).
6. **D8 scan.** `tests/data/test_no_gtap11.py` scans `gtap6_3x4` and `gtap7_3x4`
   too and passes; `tests/data/test_gtap10_bases.py` checks the 3x4 build.
7. **Docs and gates.** Measured docs that quote 3x4 numbers (coverage matrix,
   benchmarks) through their scripts or the gates; `uv run pytest -m "not gams"`,
   `uv run pytest -m gams -k 3x4`, and `scripts/gtap/run_parity_gates.py` GREEN at
   the final clean commit. No push, no PR.

A progress ledger with every ruling is kept at
`.superpowers/sdd/plan-pr2-3x4/progress.md` (not committed).

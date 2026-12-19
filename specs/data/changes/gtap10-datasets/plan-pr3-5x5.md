# Free GTAP 10A datasets, PR 3 (5x5) Implementation Plan

**Goal:** Replace `gtap6_5x5` and `gtap7_5x5` with their GTAP 10A aggregations,
re-record every reference of `gtap7_5x5`, re-measure every pin, and leave no GTAP 11
content for 5x5. Issue MAR-355 (child of MAR-326).

**Recipe:** `plan-pr2-3x4.md` (and `plan-pr1-3x3.md` before it), with the tools
PR 1 added (`data/gtap10`, `data/gtap7_rungtap`, `scripts/data/scan_gtap_release.py`
with `MIN_HITS = 3`). No tool folder that a record hashes is edited. Global
constraints, review focus and decisions D1–D9 of the PR 1 plan and `design.md`
apply unchanged.

## What 5x5 has (measured at `1f527506`)

- `gtap6_5x5`: data only (no references).
- `gtap7_5x5`: 36 records, the same set as 3x4: 20 GAMS (4 `.nl` with the phases
  base, check, shock, altertax; 8 NLP local; 8 MCP on NEOS), 13 `gempack`
  (11 matrix, 2 altertax), 2 `gemsim` levels6, 1 `sltoht`. No `equilibria_*`,
  Julia or sample folders.
- No golden, GDX specimen or `*_main.json*` names 5x5 (`git ls-files`, `zcat`).
- Same element names in the GTAP 10A aggregation: regions USA, EU_28, CHN,
  LatinAmer, ROW; commodities Agri, Food, Energy, Manuf, Svces; five endowments.
- Pins that read 5x5 data: `_capflex_risk_oracle.py` (capFlex risk), the
  `.nl` and coverage rows of `scripts/gtap`, and whatever the suites that name 5x5
  find (`git grep 5x5 tests src scripts`).

## Tasks

1. **This plan** (commit `docs(specs): plan for MAR-355, PR 3 of MAR-326, the 5x5 datasets`).
2. **Bases.** Check `~/datos/gtap10_aggs/out/5x5` with `build_bases.check_slug`
   (re-run `runagg_vm_job.py --size 5x5` only if stale). `git rm` the 36 result
   folders, run `build_bases.py` into both folders, record both `source.yaml` with
   `write_source.py --kind data --no-run` as for 3x4 (D1 licence text, raw files as
   `--external`).
3. **GEMPACK references.** `data/gtap7_rungtap/tools/regenerate.py --dataset
   gtap7_5x5 --from d2548cad`, alone on the VM and with no local GAMS job running:
   11 matrix, 2 altertax, 2 levels6, 1 sltoht. Then `test_gtap7_gempack_parity.py`,
   `tests/compare` and the levels tests on 5x5.
4. **GAMS references.** `data/gtap7/gams/tools/regenerate_gams.py --datasets
   gtap7_5x5 --where local` (12 jobs, GAMS 53.5) and `--where neos` (8 MCP jobs,
   e-mail from `$NEOS_EMAIL` only). Each MCP phase must end with model status 1.
5. **Pins.** Run the suites that name 5x5, re-measure every data value that moved
   (old -> new in the commit message), and stop on any gap past a stated tolerance
   (parity cascade first, D7).
6. **D8 scan.** `tests/data/test_no_gtap11.py` scans `gtap6_5x5` and `gtap7_5x5`
   with an empty expected result; `tests/data/test_gtap10_bases.py` checks the 5x5
   build.
7. **Docs and gates.** Measured docs that quote 5x5 numbers through their scripts
   or the gates; `uv run pytest -m "not gams"`, `uv run pytest -m gams -k 5x5`, and
   `scripts/gtap/run_parity_gates.py` GREEN at the final clean commit. No push, no PR.

A progress ledger with every ruling is kept at
`.superpowers/sdd/plan-pr3-5x5/progress.md` (not committed).

# Free GTAP 10A datasets design

## Context

Measured on `main` (`d2548cad`, 2026-12-14).

| Dataset | Recorded results | Size |
|---|---|---|
| `gtap6_3x3` | 10 GEMSIM | 8.8 MB |
| `gtap6_10x7` | 10 GEMSIM | 11 MB |
| `gtap6_20x41` | 12 GEMSIM (10 runs, 2 tariff runs also at Gragg 20-40-60) | 84 MB |
| `gtap6_3x4`, `gtap6_5x5`, `gtap6_15x10` | none (data only) | < 1 MB each |
| `gtap7_3x3` | 45 | 25 MB |
| `gtap7_3x4`, `gtap7_5x5` | 36 each | 26, 46 MB |
| `gtap7_10x7`, `gtap7_15x10` | 38, 37 | 135, 273 MB |
| `gtap7_20x41` | 20 (local only) | 256 MB |

By tool, gtap7: 102 GAMS, 79 `gempack` (RunGTAP's `gtapv7.exe`/`altparv7.exe`),
12 GEMSIM (`levels6`, a patched TAB), 6 `sltoht`, 6 equilibria Pyomo photos,
plus a few derived folders (`julia_logvalue_calibrated`, `sl4levels_sample_sic`,
`equilibria_*`). gtap6: 32 GEMSIM. About 300 files under `tests/`, `src/`,
`scripts/`, `docs/` and `.github/` name these datasets; many pin numbers that
come from the data.

`gtap6_3x3` ships in the wheel (`pyproject.toml` force-include, `load_bundled`).

### What was checked before this design (2026-12-14, VM `JAX-WIN`)

- **The new bases.** GTAP 10A, 2014, aggregated to the six sizes with
  `runagg.bat 2014 AUTO` and our own `maphar.dat`. Element names are the same
  as today's datasets (3x3: USA, EU_28, ROW; Food, Mnfcs, Svces; five
  endowments). All six have DREL `v10A_2014_Jan2020`; S-I balances within
  4e-7, margins within 5.2e-7, cif/fob within 2e-5 (20x41). Each output has the
  GTAP 6 files and a `GTAPv7/` folder.
- **gtap6 with no GEMPACK licence.** RunGTAP's root `gtap.exe` is another GTAP
  version (extra `pgov`, `qg`, `qp`, `ava`; the `endow_std` closure does not
  fit). `CORRSENS\gtap.exe` is GTAP 6.2 plus a sensitivity add-on, neutralised
  by its noise headers (EDUM, VEDM, COVE, CHLE, ASHK, ADUM, VADM, COVA, CHLA at
  zero or 1/6) and `exogenous delunitysens; endogenous COV_ESUBD2 COV_AOALL2
  COVERR_A;` in the `.cmf`. It computes ESUBM as 2 * ESUBD. On the new 3x3
  with `ESBM = 2 * ESBD` our gtap6 template matches CORRSENS in all ten
  experiments: worst 1.6e-5 points, 1.2e-6 relative on `updated.har` values,
  nothing past `parity.TOL_POINTS`/`TOL_VALUES` (the four add-on variables left
  out of the compare). Control: the same run without the doubling is off in
  146 cells, up to 0.26 points.
- **gtap7 with no GEMPACK licence.** The repository's
  `data/gtap7/gempack_rungtap375/gtapv7.tab` is RunGTAP 3.75's `gtapv7.tab`
  (sha256 `67cb2c67…`). Rerunning `gtap7_3x3` `tm10` capFlex on the VM with
  RunGTAP's `gtapv7.exe` and `sltohta.exe` gives the recorded `sl4dump.har` and
  `updated.har` bit for bit (only the XX* label headers differ).

## Approaches

1. **One pull request for everything.** Main never mixes old and new data, but
   the pull request is around 900 MB of changes and hundreds of test edits, too
   large to review, and the gates run for hours on it.
2. **One pull request per dataset size (chosen by the maintainer).** Each pull
   request replaces one size in both models (for example `gtap6_3x3` and
   `gtap7_3x3`): data, every reference, and every pinned number. Main never has
   two datasets with the same name, and each pull request is reviewable. For a
   few days main holds some new and some old sizes.
3. **New names next to the old ones** (`gtap7_10a_3x3`), deleting the old
   names at the end. Nothing is mixed, but every test, doc and script is
   renamed twice and the old data stays in main longer.

## Decisions (maintainer, 2026-12-14)

- **D1. Source.** GTAP 10A, year 2014, all six sizes including the ones above
  10 regions or commodities; `source.yaml` cites Aguiar, Chepeliev,
  Corong, McDougall and van der Mensbrugghe (2019), "The GTAP Data Base:
  Version 10", Journal of Global Economic Analysis 4(1). GTAP 10A is in the
  GTAP archive (releases two or more versions old are free to download); the
  maintainer decided to publish the aggregations, all sizes, without a separate
  request to GTAP. The `license` field of each `source.yaml` says exactly that:
  GTAP 10A archive release, aggregated by equilibria, cite Aguiar et al. (2019).
- **D2. Same names and sizes.** The datasets keep their names; no test or doc
  is renamed.
- **D3. gtap6 references: CORRSENS with `ESBM = 2 * ESBD`.** Written into the
  gtap6 bases' `default.prm`. The gtap7 bases keep GTAPAgg's ESBM.
- **D4. gtap7 GEMPACK references: RunGTAP's `gtapv7.exe` and `altparv7.exe`,
  and `sltohta.exe`** for the dump.
- **D5. The 12 `levels6` references** are solved with `gtapv7.exe` and their
  six extra levels (y, qinv, rore, pinv, pva, pe) are derived as
  `LEVB * (1 + pct/100)`, with `LEVB` from
  `tests/compare/oracles/levb_six_vars.py`. No GEMSIM.
- **D6. One pull request per size** (approach 2), `3x3` first because it ships
  in the wheel.
- **D7. Tolerances do not move.** A cell past tolerance on the new data is
  found with the parity cascade (cross-inject both ways before any
  explanation); a new exception needs the maintainer's approval. Exceptions
  tied to the old data (for example the `gtap6_20x41` VIWS identity cells) are
  removed when they no longer apply.
- **D8. GTAP 11 content outside the twelve dataset folders is in scope.** The
  GDX specimens in `data/gdx_tests/gtap7_3x3_*` (and their gdxdump
  snapshots), goldens built from the data (`tests/babel/har/golden/`,
  `tests/family/golden/`, `*_main.json.gz`) and measured baselines
  (`scripts/gtap/perf_baseline_*.json`) are regenerated from the new data in
  the pull request of their size. Tracked GDX files under `scripts/gtap/` that
  no test reads (`final_parity/`, `parity_results/`, `full_comparison/`,
  `comparison_output/`) are deleted in the first pull request (3x3). After the
  last pull request, a DREL scan of every tracked `.har`/`.prm` and a search
  for the old values must find no GTAP 11 content.
- **D9. A reference that cannot be re-recorded.** Its cause is looked for with
  the parity cascade first. If it still cannot be produced (a solver that does
  not converge, a VM run that does not finish), it is dropped with a note in
  `data/README.md` and in the pull request, and only with the maintainer's
  approval in that pull request, as for a cell exception. The test that read it
  drops that case in the same pull request.

## Design

### Tools: `data/gtap10/`

A new tools folder that makes the bases, recorded with `write_source`:

- `<size>.agg`, the six GTAPAgg mappings (today `~/datos/gtap10_aggs/*.agg`).
- `make_agg.py` and `make_maphar.py` (today scratch scripts): write `.agg`
  and `maphar.dat` (H1/H2/H6, DREG/DCOM/DEND, ETRE, SLUG).
- A VM job that runs `runagg.bat 2014 AUTO` on `C:\gtap10` and copies back the
  outputs, in the style of `rungtap_vm_job.py`.
- A post-step that writes the repository files: the gtap6 base with
  `ESBM = 2 * ESBD` and without XX* headers; the gtap7 base from `GTAPv7/`
  with `baserate.har` and `v7_consolidated.gdx`
  (`data/gtap7/gams/tools/har_to_consolidated.py`).

The GTAP 10A package itself (`GTAP10A_GTAP_AY.pkg`) is not committed; the
`source.yaml` names it with its sha256.

### Recording the references

| References | Program | Where |
|---|---|---|
| gtap6 GEMSIM runs | `CORRSENS\gtap.exe` + `sltohta.exe`, the `.cmf` with the two add-on lines; noise headers in a VM-only copy of `default.prm` | VM |
| gtap7 `gempack` matrix, altertax, Burfisher, swaps | `gtapv7.exe`, `altparv7.exe`, `sltohta.exe` | VM |
| gtap7 `levels6` | `gtapv7.exe` + derived levels (D5) | VM + Mac |
| gtap7 GAMS (`gams_*`) | GAMS 53.5, `regen_gams_reference.py` (`--where neos` where `data/README.md` says so: MCP beyond `gtap7_3x3` ifSUB=1, and the largest size) | Mac or NEOS |
| equilibria photos and derived folders | equilibria, at a clean commit | Mac (20x41 on JAX) |

The tool name in `source.yaml` stays what the test asks for (`gemsim`,
`gempack`, …) so `reference()` calls do not change; `external` records the
RunGTAP program and its sha256 and `notes` says it is RunGTAP's program.
Known trap: `rungtap_vm_job.py` reports completion when the console has
"completed without error"; the recording job must also fail when
`sl4dump.har` is missing.

### One pull request per size

Order: `3x3`, `3x4`, `5x5`, `10x7`, `15x10`, `20x41`. Each pull request:

1. Replaces the size's data in `data/gtap6/` and `data/gtap7/`.
2. Deletes and re-records every result folder of that size.
3. Re-measures every pinned number of that size (counts in
   `test_gtap6_parity.py`, cell exceptions, family photos, quickstart output,
   measured docs) and runs the parity cascade on any gap.
4. Runs the GTAP gates (`scripts/gtap/run_parity_gates.py`) and, for 20x41,
   the local-only slow tests.

The last pull request also regenerates the paper tables
(`scripts/paper/run_tables.py`) and archives this change.

## Left to the builder

- Which pinned numbers each size touches: found by running the suite on the
  new data, not by guessing.
- Whether a derived folder (`julia_logvalue_calibrated`, `sl4levels_sample_sic`,
  `equilibria_table1_v061`) is re-recorded or dropped: re-record when a test
  reads it, drop it when nothing does, and say which in the pull request.
- `gtap6_3x4`, `gtap6_5x5`, `gtap6_15x10` have no references: data only.

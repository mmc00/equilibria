# Free GTAP 10A datasets, PR 1 (3x3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `gtap6_3x3` and `gtap7_3x3` with their GTAP 10A aggregations and re-record every reference of both, with no GEMPACK licence.

**Architecture:** Three new tools folders drive the Windows VM from the Mac over ssh, as `data/gtapcour_rungtap/tools/rungtap_vm_job.py` does: `data/gtap10/` makes the bases, and `data/gtap6_rungtap/` and `data/gtap7_rungtap/` record the GEMPACK references with RunGTAP's programs. The folders every existing record hashes (`data/gtap7/gempack/tools`, `data/gtap7/gams/tools`, `data/gtap6_shocks/tools`) are imported from but never edited, because editing one makes every size's records stale (`src/equilibria/sources.py:31`). GAMS references use the existing `regen_gams_reference.py`, unchanged.

**Tech Stack:** Python 3.12 via `uv run`, `equilibria.babel.har` (read_har/write_har), `scripts/dev/write_source.py`, ssh/scp to `Administrator@192.168.88.59` (RunGTAP 3.75 at `C:\rungtap375`, GTAP 10A at `C:\gtap10`), GAMS 53.5 locally and NEOS, pytest.

**Spec:** `specs/data/changes/gtap10-datasets/design.md` (decisions D1–D9), `proposal.md`, `specs/specs.md`.

## Global Constraints

- Everything committed is English; commit messages `type(area): what changed (MAR-326)`.
- Nothing from the private client data in any file, commit or PR text: run the local private-data scan on every PR text and on the branch before a push.
- No push, PR or merge without the maintainer's explicit OK for that step.
- Tolerances do not move (D7): `parity.TOL_POINTS` 1e-4 points, `TOL_VALUES` 1e-5 relative for gtap6; each gtap7 test keeps its own bound. A new cell exception or a dropped reference (D9) needs the maintainer's OK in the PR.
- Every validation run at a clean commit; quote `git rev-parse --short HEAD` with the result.
- No Bash command may contain the text of the largest dataset name (hook); 3x3 work never needs it.
- A Pyomo run at most 3 minutes (ADR-0014); 3x3 is well under.
- `rungtap_vm_job.py`-style checks must also fail when `sl4dump.har` is missing.

## Review Focus

1. A VM run that prints "completed without error" but leaves no `sl4dump.har` (sltohta failed): the job must fail and write nothing under `data/`. Test in Task 3 and Task 4.
2. A base with XX* headers or a 1-D int32 header: RunGTAP programs crash on it. The base writer must drop XX* and write 1-D ints as 2-D without set names. Test in Task 1.
3. A `run.cmf` with the two CORRSENS add-on statements read by `gtap6.cmf.read_run`: must be accepted as the std/unemp closure, not rejected as an extra exogenous. Test in Task 3.
4. A CORRSENS `sl4dump.har` carrying `COVERR_A`, `COV_AOALL2`, `COV_ESUBD2`, `delunitysens`: `parity.compare_run` must skip exactly these four, not raise "not mapped". Test in Task 3.
5. GTAP 11 content left in a 3x3 file outside the two dataset folders (a golden, a GDX specimen): the D8 scan must find none for 3x3. Test in Task 6.

## Decision gate before Task 5 (maintainer)

The three `gtap7_3x3` Pyomo photos (`equilibria_pyomo-photo_*`) are **frozen**: the capture that made them was deleted, and regenerating one needs MAR-218 (port the capture to the core) first (`src/equilibria/family/photos.py:9-11`). The same holds for `equilibria_period_snapshot` (marked FROZEN) and `equilibria_table1_v061` (made by release v0.6.1). Under D9 these need the maintainer's decision before Task 5: (a) do MAR-218 first, (b) drop the 3x3 photos and the tests that read them, keeping family parity against GAMS. Ask; do not choose.

---

### Task 1: `data/gtap10/` makes the bases

**Files:**
- Create: `data/gtap10/{3x3,3x4,5x5,10x7,15x10,20x41}.agg` (copied from `~/datos/gtap10_aggs/*.agg`; the largest one by its file name, never typed in a Bash command)
- Create: `data/gtap10/tools/make_agg.py`, `data/gtap10/tools/make_maphar.py` (from the scratch copies in the 2026-12-14 session scratchpad `a34a0338…/scratchpad/`)
- Create: `data/gtap10/tools/runagg_vm_job.py`, `data/gtap10/tools/build_bases.py`
- Create: `data/gtap10/source.yaml` (kind `model`, via `write_source.py --no-run`)
- Test: `tests/data/test_gtap10_bases.py`

**Interfaces:**
- Produces: `build_bases.build(raw: Path, gtap6_out: Path, gtap7_out: Path) -> None`. `raw` is one `~/datos/gtap10_aggs/out/<size>/` folder. It writes `sets.har`, `basedata.har`, `default.prm`, `baserate.har` into `gtap6_out`, the same plus `v7_consolidated.gdx` (from `data/gtap7/gams/tools/har_to_consolidated.py`, imported) into `gtap7_out`.
- Produces: `build_bases.gtap6_prm(prm: dict) -> dict`, which sets `ESBM = 2 * ESBD` and drops XX* headers.
- Produces: `runagg_vm_job.main(["--size", s, "--host", h, "--out", p])`, which runs `runagg.bat 2014 AUTO` in `C:\gtap10` with the size's `maphar.dat` and copies the outputs back.

- [ ] **Step 1: Write the failing tests** in `tests/data/test_gtap10_bases.py`, on `~/datos/gtap10_aggs/out/3x3` (skip when it is absent):
  - `test_gtap6_prm_doubles_esbd`: `gtap6_prm(read_har(raw/"default.prm"))["ESBM"].array == 2 * ESBD` exactly, and no key starts with `XX`.
  - `test_build_writes_both_models`: after `build`, both folders have the files listed above; `read_har(gtap6/"default.prm")["DREL"]` contains `v10A_2014_Jan2020`; the gtap7 `default.prm` ESBM equals the raw one (D3).
  - `test_ints_are_2d`: every int32 header written is 2-D with no set names.
  - `test_base_balances`: S-I within 1e-6 relative per region on both bases (`load_gtap6` for gtap6, the gtap7 loader for gtap7).
- [ ] **Step 2: Run** `uv run pytest tests/data/test_gtap10_bases.py -v`. Expected: FAIL, `build_bases` not found.
- [ ] **Step 3: Implement** `build_bases.py` and `runagg_vm_job.py` (ssh/scp as in `rungtap_vm_job.py`; fail when any expected output is missing).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Re-run the 3x3 aggregation on the VM** with `runagg_vm_job.py --size 3x3`, and check that the new outputs have the same sha256 as `~/datos/gtap10_aggs/out/3x3/` (the tool reproduces the base).
- [ ] **Step 6: Record** `data/gtap10/source.yaml`: `write_source.py --kind model --model gtap10 --no-run`, with `--source` naming GTAP 10A (`GTAP10A_GTAP_AY.pkg`, its sha256 as `--external`) and GTAPAgg2, and `--license` with the D1 text.
- [ ] **Step 7: Commit** `feat(data): GTAP 10A aggregation tools (MAR-326)`.

### Task 2: swap the two 3x3 bases

**Files:**
- Modify: `data/gtap6/gtap6_3x3/{sets.har,basedata.har,default.prm,baserate.har,source.yaml}`
- Modify: `data/gtap7/gtap7_3x3/{sets.har,basedata.har,default.prm,baserate.har,v7_consolidated.gdx,source.yaml}`
- Delete: every result folder under both (they are re-recorded in Tasks 3–5)

**Interfaces:**
- Consumes: `build_bases.build` (Task 1).

- [ ] **Step 1:** `git rm -r` every subfolder of `data/gtap6/gtap6_3x3` and `data/gtap7/gtap7_3x3`.
- [ ] **Step 2:** Record both bases through `write_source.py --kind data` running `build_bases.py` (the command is recorded), with `--input` pointing at `gtap10/3x3.agg` and the D1 licence text.
- [ ] **Step 3:** Run `uv run pytest tests/data -q`. Expected: the tree check passes, apart from the missing result folders that tests ask for (listed in the run's output; Tasks 3–5 bring them back).
- [ ] **Step 4: Commit** `feat(data): gtap6_3x3 and gtap7_3x3 from GTAP 10A (MAR-326)`.

### Task 3: gtap6 references with CORRSENS

**Files:**
- Create: `data/gtap6_rungtap/tools/corrsens_job.py`, `data/gtap6_rungtap/tools/regenerate.py`, `data/gtap6_rungtap/source.yaml`
- Modify: `src/equilibria/templates/gtap6/cmf.py` (`read_run` drops the add-on statements)
- Modify: `src/equilibria/templates/gtap6/parity.py` (`CORRSENS_ADDON` skipped in `compare_run`)
- Modify: `tests/templates/gtap6/test_gtap6_parity.py` (`COUNTS["gtap6_3x3"]`, re-measured)
- Test: `tests/templates/gtap6/test_gtap6_cmf.py`, `tests/scripts/test_corrsens_job.py`

**Interfaces:**
- Produces: `parity.CORRSENS_ADDON: frozenset[str] = {"COVERR_A", "COV_AOALL2", "COV_ESUBD2", "delunitysens"}`.
- Produces: `cmf.CORRSENS_LINES = ("exogenous delunitysens;", "endogenous COV_ESUBD2 COV_AOALL2 COVERR_A;")`.
- Produces: `corrsens_job.vm_prm(prm: dict, sets: dict) -> dict` (the noise headers EDUM/ASHK/ADUM 0, VEDM/VADM 1/6, COVE/CHLE/COVA/CHLA zero, COVA/CHLA written with no set names, no XX*) and `corrsens_job.vm_cmf(text: str) -> str` (inserts `CORRSENS_LINES` after the `!   shocks` banner; raises if the banner is not there exactly once).

- [ ] **Step 1: Write the failing tests:**
  - `test_read_run_accepts_corrsens_lines`: `read_run` on a std and an unemp cmf passed through `vm_cmf` gives the same `Gtap6Run` as on the original cmf.
  - `test_compare_run_skips_addon`: a reference dict with the four add-on names plus the mapped ones raises nothing, and none of the four appears in `gaps.by_var`.
  - `test_vm_prm_neutral` and `test_vm_cmf_once`: the values above; `vm_cmf` raises on a text with no banner or two banners.
  - `test_job_fails_without_dump`: with `subprocess` monkeypatched so the console says "completed without error" but no `sl4dump.har` comes back, `corrsens_job.main` returns 1 and leaves `--out` empty.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement.** `corrsens_job.py` builds the VM-only copy of the base (`vm_prm`) and the cmf (`vm_cmf`) in a temporary folder, then runs `C:\rungtap375\CORRSENS\gtap.exe` and `sltohta.exe` as `rungtap_vm_job.run_job` does (import it from `data/gtapcour_rungtap/tools`, unchanged). `run.cmf` in the result folder is the cmf actually run. `regenerate.py` lists the ten 3x3 experiments from `data/gtap6_shocks/cmf/gtap6_3x3/` and records each with `write_source.py --kind result --model gtap6 --dataset gtap6_3x3 --tool gemsim --tool-version rungtap-3.75 --variant experiment=<e> --external gtap.exe=C:\rungtap375\CORRSENS\gtap.exe --notes "RunGTAP 3.75 CORRSENS\gtap.exe (GTAP 6.2 with ESBM = 2*ESBD), not GEMSIM"`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Record** the ten references (VM up), then `uv run pytest tests/templates/gtap6 -q -k 3x3`. Update `COUNTS["gtap6_3x3"]` to the measured `(compared, excluded)` and remove any `CELL_EXCEPTIONS` entry of gtap6_3x3 that names no failing cell. Expected: every cell within tolerance. The 2026-12-14 dry run gave a worst of 1.6e-5 points. If a cell is past tolerance, stop and use the parity cascade (D7).
- [ ] **Step 6: Commit** `feat(gtap6): gtap6_3x3 references from RunGTAP CORRSENS (MAR-326)`.

### Task 4: gtap7 GEMPACK references with RunGTAP's programs

**Files:**
- Create: `data/gtap7_rungtap/tools/vm_job.py`, `data/gtap7_rungtap/tools/regenerate.py`, `data/gtap7_rungtap/source.yaml`
- Test: `tests/scripts/test_gtap7_rungtap_job.py`

**Interfaces:**
- Consumes: `run_gempack_matrix.prepare` and `_force_rdlt`, `altertax_job`'s parameter writers, `levels_job`'s levels export, imported from `data/gtap7/gempack/tools` without editing it.
- Produces: `vm_job.main([...])` with `--mode {matrix,altertax,levels6,sltoht}`, writing the same file names as today's folders (`run.cmf`, `sl4dump.har`, `updated.har`, `decomp.har`, `solve_console.txt`, `sltoht_console.txt`; for levels6 also the levels file the tests read today).
- Produces: `vm_job.levels6(levb: dict[str, dict[str, float]], pct: dict[str, np.ndarray]) -> dict[str, np.ndarray]`, which computes `levb * (1 + pct/100)` for y, qinv, rore, pinv, pva, pe (D5).

- [ ] **Step 0 (spike, VM):** check whether RunGTAP's `sltohta.exe` exports levels (`-SHL`) the way `levels_job.export_levels` needs. If it does not, the `sltoht` folder (`sltoht_tm10_s8-16-32_capflex`) is a D9 case: ask the maintainer.
- [ ] **Step 1: Write the failing tests:**
  - `test_levels6_formula`: `levels6({"y": {"USA": 100.0}}, {"y": array([10.0])})["y"] == [110.0]`.
  - `test_levels6_matches_recorded`: on the old `gtap7_3x3` levels6 capflex result (taken from `git show d2548cad:` into a tmp dir), `levels6(levb_six_vars.levb(<old base>), pct from its sl4dump)` equals its recorded post-sim levels within 1e-6 relative. This proves D5 before the old folders are gone.
  - `test_job_fails_without_dump`: as in Task 3.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `vm_job.py` (`prepare` builds the run folder locally, the job ships it to `C:\rungtap375\work\…`, runs `gtapv7.exe` or `altparv7.exe` and `sltohta.exe`, and fails without `sl4dump.har`). `regenerate.py` lists every 3x3 GEMPACK variant recorded at `d2548cad` (13 gempack, 2 levels6, 1 sltoht) and records each with `write_source.py`, keeping the old `--tool` and `--variant`, plus `--tool-version rungtap-3.75` and `--external` for each RunGTAP program.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Record** the 16 references (VM up), then `uv run pytest tests/templates/gtap/test_gtap7_gempack_parity.py tests/compare -q -k 3x3`. Expected: PASS; past tolerance means stop (D7).
- [ ] **Step 6: Commit** `feat(gtap7): gtap7_3x3 GEMPACK references from RunGTAP (MAR-326)`.

### Task 5: gtap7 GAMS references and equilibria folders

**Files:**
- Re-create: the 20 `gams_*` folders of `gtap7_3x3`; the `equilibria_*`, `julia_logvalue_calibrated` and `sl4levels_sample_sic` folders according to the decision gate and the design's builder rule.

- [ ] **Step 1:** For each `gams_*` variant recorded at `d2548cad`, rerun its recorded command (from its old `source.yaml`) with `regen_gams_reference.py`, under `write_source.py`, local for 3x3 (`data/README.md`). Do not edit `data/gtap7/gams/tools`.
- [ ] **Step 2:** For each remaining folder, `git grep` its name in `tests/` and `src/`. If something reads it, regenerate it with the command in its old `source.yaml`. If nothing reads it, drop it and list it in the PR. A frozen one follows the decision gate.
- [ ] **Step 3: Run** `uv run pytest tests/templates/gtap tests/parity tests/family -q -k 3x3` at a clean commit. Expected: PASS, or gaps that go to the parity cascade.
- [ ] **Step 4: Commit** `feat(gtap7): gtap7_3x3 GAMS and equilibria references on GTAP 10A (MAR-326)`.

### Task 6: GTAP 11 content outside the dataset folders (D8, 3x3 part)

**Files:**
- Delete: `scripts/gtap/comparison_output/cgebox_work/results.gdx`, `scripts/gtap/final_parity/gams_results.gdx`, `scripts/gtap/full_comparison/gtap_full/gtap_results.gdx`, `scripts/gtap/parity_results/gams_results/gams_results.gdx`, and any script that only reads them (`git grep`).
- Regenerate: `data/gdx_tests/gtap7_3x3_*.gdx` and their `.gdxdump.json.gz`; `tests/family/golden/ifsub_closure_gtap7_3x3.npz`; every `tests/**/golden/*_main.json*` whose content changes on the new 3x3 (run the tests: the ones that fail on data are the ones to regenerate, with the command the golden's test or script documents).
- Create: `scripts/data/scan_gtap_release.py`
- Test: `tests/data/test_no_gtap11.py`

**Interfaces:**
- Produces: `scan_gtap_release.scan(root: Path, datasets: Iterable[str]) -> list[str]`, the files under the given dataset names whose DREL is not `v10A_2014_Jan2020`, plus GDX/golden files that hold a value found only in the old base (old base read from `git show d2548cad:`).

- [ ] **Step 1: Write the failing test** `test_3x3_has_no_gtap11`: `scan(repo, ["gtap6_3x3", "gtap7_3x3"]) == []`.
- [ ] **Step 2: Run** it. Expected: FAIL, listing the specimens and goldens.
- [ ] **Step 3:** Delete and regenerate as listed; implement `scan`.
- [ ] **Step 4: Run** the test and `uv run pytest -m "not gams" -q` at a clean commit. Expected: PASS.
- [ ] **Step 5:** Add the new test files to `.github/test_files_python.txt` (by hand, sorted).
- [ ] **Step 6: Commit** `chore(data): no GTAP 11 content left for 3x3 (MAR-326)`.

### Task 7: docs, wheel, gates, PR

- [ ] **Step 1:** Regenerate the quickstart outputs and measured docs that mention 3x3 numbers (`docs/site/guide/*parity_matrix*.md` through their scripts; the GTAPCOUR quickstart is not 3x3 GTAP data, so leave it). Build the wheel (`uv build`) and check that `load_bundled("gtap6_3x3")` reads DREL `v10A_2014_Jan2020`.
- [ ] **Step 2:** Run `uv run pytest -m gams -q -k 3x3` and `uv run python scripts/gtap/run_parity_gates.py` at a clean commit (about 20 min). Commit the docs they rewrite.
- [ ] **Step 3:** Write the PR body (`mattpocock-skills:pr`) with: the SHA, the counts before and after, every dropped folder or exception and its D9 approval, and the scan result. Run `scan_private.py text` on it and `scan_private.py push` on the branch.
- [ ] **Step 4:** Ask the maintainer for the OK to push and open the PR. With `EQUILIBRIA_FAMILY_PYTHON=/opt/homebrew/envs/eq-mumps/bin/python` for the pre-push hook.

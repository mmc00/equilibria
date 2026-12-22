# Free GTAP 10A datasets, PR 7 (follow-ups) Implementation Plan

**Goal:** Close the minor findings left by PRs 1 to 6 of MAR-326 now that every size
is on GTAP 10A (main at `ea4a3b71`), so no code, test, tool or document still speaks
of the GTAP 11 datasets as if they were current. Issue MAR-361.

**Rules:** the global constraints and D1–D9 of the PR 1 plan, and the rulings of PRs 4
to 6, apply. No tolerance, bound or exception moves; a measured value that changes is
re-measured with old -> new in the commit message. A tool folder that records hash is
edited only when the task says so, and then every record that hashes it is
re-recorded (or the edit is dropped).

## Tasks

1. **This plan.**
2. **Code and tests (no data):**
   - `test_calibrate_base_on_core.py`, `test_default_tariff_shock.py`: docstrings say
     "recorded on main"; the 3x3 cases hold the core to itself.
   - `tests/data/test_gtap6_shocks_cmf.py`: delete the test with no cases left
     (line ~221) and `_on_gtap10a`.
   - `scan_gtap_release.py`: the number pattern also matches numbers without a
     decimal point (with a test); re-check every size's scan stays empty and the GTAP
     11 archives are still caught.
   - `release_check`: parse sltohta's "10.0-002" banner (with a test).
   - `src/equilibria/templates/gtap6/parity.py` (Exceptions 1 and 2 of 20x41 runs that
     no longer exist), the `test_gtap6_parity.py` docstring, `levb_six_vars.py:99`.
3. **Tools:**
   - `runagg_vm_job.py`: delete `run.txt` and `output\` before the run, check the ssh
     exit code.
   - `build_bases.py`: build in a temp folder, copy only after the saving–investment
     check.
   - GEMPACK re-record tools that still plan 20x41 jobs or GTAP 11 cells:
     `data/gtap6_shocks/tools/regenerate.py`, `make_cmf.py`,
     `data/gtap6_shocks/cmf/gtap6_20x41*`, `data/gtap6_shocks/cmf/gtap6_3x3` (kept only
     for a hash), `test_gtap6_shocks_jobs.py`, `data/gtap7/gempack/tools/regenerate_paper.py`.
     Before editing a hashed tool folder, list which records hash it; if any would go
     stale, stop and report (decision for the maintainer).
   - Julia: note the ETRQ override in `julia_logvalue_calibrated/source.yaml`.
4. **Comments in Pyomo model files and the photo retake:** the GTAP 11 15x10 numbers
   in `gtap_model_equations.py` and `gtap_parameters.py` (~177 cells -> 162; the xma
   value). Editing them makes every photo stale, so retake all photos in the same
   change: `regen_photos.py --all` (20x41 is the approved ~16 min Pyomo exception).
5. **Docs measured on GTAP 11**, regenerated through their scripts where one exists,
   else corrected by hand with a source: the GEMPACK coverage page
   (`gen_gempack_doc.py`), `scripts/gtap/coverage_matrix.py` rows and notes and the
   pages they feed, `docs/roadmap.md`, `nlp_timing.csv` / `benchmarks.md`,
   `gtap7_gempack_linearization_study.md`, `gtap6_quickstart.md`, `jax_backend.md`,
   `templates.md`. A number that cannot be re-measured within the run-time rules is
   removed or marked as measured on GTAP 11, not left as current.
6. **Left out on purpose:** `tests/family/golden/unit_sigma_rows.json` (needs macOS
   Python 3.13 with jax; no env has it) — noted, not changed.
7. **Gates and tests** GREEN at the final clean commit.

Ledger: `.superpowers/sdd/plan-pr7-followups/progress.md` (not committed).

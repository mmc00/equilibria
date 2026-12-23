---
name: port-to-jax
description: Use when moving an equilibria CGE model (a blocks template, or an original GAMS/GEMPACK model) to the JAX family backend with no Pyomo model, or when a family run of a non-GTAP template fails, is not square, or does not match its reference.
---

# Port a model to the JAX (family) backend

A Pyomo run stops at 3 minutes (ADR-0014): debug on Pyomo with the small datasets, and measure a large dataset only here, on JAX (`backend="family"`, never capped).

Two stretches: (1) original GAMS/GEMPACK code to equilibria blocks, with parity against the original (the `gams-to-blocks` skill for GAMS, `gempack-to-blocks` for GEMPACK); (2) blocks to JAX (this skill). Stretch 2 is generic code that already exists: do not write a new period model, array builder or Newton. The worked example is `simple_open` (`src/equilibria/templates/simple_open/template.py`, `tests/family/test_simple_open_*.py`). Not for GTAP, which has its own route (`family/gtap_periods.py`, `family/run_setup.py`, `solver/newton_gtap.py`).

Reference: [the three generic pieces and the template wiring](references/pieces.md).

## Steps

1. Check the template is ready for stretch 2: it has a blocks `create_model()` and a Pyomo parity test against its reference.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/simple_open/test_gams_parity.py
   ```
   (Use the template's own parity test; it reads the reference through `equilibria.sources.reference(...)` and `Mapping.builtin(<model>)`, never by path.) Check: it passes. If the template has no reference data or no Pyomo parity, stop: that is stretch 1 (`gams-to-blocks` or `gempack-to-blocks`, see `## Stretch 1` below), not this skill.

2. Plan the shocks with the model owner before writing any test. One shock is not parity: agree a list of at least three, each on a different instrument (for example a trade tax, a domestic tax, a world price or productivity), and list the reference runs that exist for the dataset.
   ```bash
   uv run python -c "from equilibria.sources import iter_sources; [print(r.path, r.tool, dict(r.variant)) for r in iter_sources() if r.kind == 'result' and r.dataset == '<dataset>']"
   ```
   Check: every shock on the list has its own recorded run (simple_open: `hosoe_2x2` has one, `experiment: tariff0`, the tariff abolition, so the worked example checks one shock today). If a run is missing, stop and ask the owner for it (Errors: only one shock reference); never run GAMS from this skill. Write into the plan, as follow-ups and not skipped: another dataset (or country), and several periods in a row, when the reference has only one of each.

3. Install the `family` extra (jax is optional: without it the family tests skip and still exit 0), then run the worked example's family tests.
   ```bash
   uv sync --dev --extra family
   uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_generic_arrays.py tests/family/test_generic_periods.py tests/family/test_newton_family.py tests/family/test_simple_open_family.py
   ```
   Check: `18 passed` and no `skipped` in the last line. A skip means jax is missing: run the sync again. Do not use a Python from another checkout.

4. Wire the template as in `references/pieces.md`: a `backend: Literal["pyomo","family"]` field defaulting to `"pyomo"`, `build()` returning a fresh `GenericFamilyPeriodModel(*build_arrays(...), periods)`, `default_recipe()` with `solver=newton_family()`. Find any recipe step that touches `.pyomo`.
   ```bash
   grep -rn "\.pyomo" src/equilibria/templates/<model>/ src/equilibria/core/steps.py
   ```
   Check: no recipe step reads `.pyomo`. A hit in the template's `period_model()` or its imports (as `template.py` has) is not a step; the family steps use only the `PeriodModel` protocol (`src/equilibria/core/period_model.py`).

5. Rung 1 of the ladder: the residual at the calibration is below 1e-9. This proves the recorder reproduced every row.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_<model>_family.py -k "base"
   ```
   Check: `residual("base") < 1e-9`. If not, see Errors (recorder, not square).

6. Rung 2: `check` solves back to `base`, every cell at rel/abs 1e-9 (copy `test_check_returns_the_base`).
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_<model>_family.py -k "check"
   ```
   Check: passes, and the run code for `check` and `shock` is `"optimal"`.

7. Rung 3: no Pyomo model is built in a full run. Wrap the run in `_spies()` from `tests/family/test_family_e2e.py` and expect `{"ConcreteModel": 0, "PyomoNLP": 0, "identify_variables": 0}`. Do not assert `"pyomo" not in sys.modules`: the recorder imports `pyomo.environ`.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_<model>_family.py -k "no_pyomo"
   ```
   Check: the spy counts are all 0 for your template's test (worked example: `test_simple_open_family.py`).

8. Rung 4: the template still defaults to `backend="pyomo"`, and two runs from one template do not leak (different model objects, same results; a run with no shock returns the calibration).
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_<model>_family.py -k "leak or default"
   ```
   Check: both pass for your template (worked example: `test_simple_open_family.py`). `build()` must record anew on every call.

9. Rung 5: measure before choosing a tolerance, for every shock on the list (step 2). Run both backends against each shock's reference and report the worst gap per period, its variable, Walras and EV. `scripts/simple_open/measure_gams_gap.py` is the template (it measures simple_open's one shock); copy it for your model and loop over the shocks.
   ```bash
   uv run python scripts/simple_open/measure_gams_gap.py
   ```
   Check: you have a table with the worst gap per backend, period and shock, one row block per shock on the list (simple_open: 4.2e-11 at shock `E[MLK]`, EV diff 1.7e-10, Pyomo and family alike). Give it to the model owner: they set the tolerance (simple_open uses 1e-9, a precedent, not a default). Pyomo is measured too, so a gap can be blamed on the reference and not the port.

10. Write the parity test at the owner's tolerance, for every shock. Tighten a copy of the compare map inside the test (`dataclasses.replace(v, tol=Tolerance(...))`, as `tests/family/test_simple_open_gams_parity.py` does); never edit the shared yaml. Parametrize the run over the shock list, each shock with its own reference (`reference(<dataset>, "gams", experiment=<name>)`), and compare every cell of every period. Add a test that each shock moves the model: per shock, the largest relative change from `base` to `shock` over the cells the shock does not set is far above the tolerance, in our run and in the reference (a shock that never reached the model, or a reference run of a no-op, cannot pass).
    ```bash
    uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_<model>_gams_parity.py
    ```
    Check: passes, with one parity case per shock and period and one moves case per shock (the worked example has 6 tests for its one shock: copy its shape, not its count), and `git diff -- src/equilibria/compare/maps` is empty.

11. Rung 6: prove the parity test can fail, for each shock. One shock at a time, give it the wrong size (for example `{"tau_m": 0.5}` instead of `{"tau_m": 0.0}`), run the test, then revert.
    ```bash
    uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_<model>_gams_parity.py
    ```
    Check: for every shock, the wrong size fails that shock's cells (and only that shock's), and the test passes again after the revert (`git diff` shows no leftover change). A shock whose wrong size still passes is not being checked.

12. List the new test files in the CI groups. The refresh rewrites both lists from a collection and drops every file that skips here, so restore what it dropped: only your own additions may remain.
    ```bash
    uv run python scripts/dev/plan_test_groups.py --refresh-files
    git diff .github/test_files_python.txt .github/test_files_gdxdump.txt
    ```
    If the diff has any `-` line, undo the refresh (`git checkout -- .github/test_files_python.txt .github/test_files_gdxdump.txt`) and add your files by hand, sorted as Python sorts:
    ```bash
    uv run python -c "from pathlib import Path; p = Path('.github/test_files_python.txt'); p.write_text(''.join(f + chr(10) for f in sorted({*p.read_text().split(), 'tests/family/test_<model>_family.py', 'tests/family/test_<model>_gams_parity.py'})))"
    ```
    Check: `git diff .github/test_files_python.txt` shows only `+` lines, for your new `tests/family/test_<model>_*.py` files.

## Errors

| Failure | Fix |
|---|---|
| `NotImplementedError` in `residual` when the family model runs | `FamilyPeriodModel.residual` is a stub: build `GenericFamilyPeriodModel`, not the GTAP class. |
| `residual` is nonzero after you deactivate a row | It counted every row. `GenericFamilyPeriodModel.residual` takes the max over active rows only (`ps.system.F(ps.x0())[ps.active]`), as the solver measures it (4cc279cb). Do not answer from reading: run `uv run pytest -q -p no:cacheprovider -o addopts= tests/family/test_generic_periods.py` and say what it shows. |
| Newton stops at 1e-7 | `newton_tr` reads `ftol` from `EQUILIBRIA_GTAP_TR_FTOL` (1e-7) when it is not passed: `newton_family(tol=...)` passes it explicitly. |
| Levels go to 0 or negative | Level blocks bound `Reals` vars below by `LEVEL_FLOOR` = 1e-5. GTAP's `MPArrays.build` only knows `NonNegativeReals`; use `build_arrays`, which takes bounds from `StateModel.lower/upper`. `newton_family` passes those `lb`/`ub` to `newton_tr` (`src/equilibria/solver/newton_family.py`), so the family Newton keeps the floor: the bug is in how the arrays were built, not in Newton. |
| `ValueError: not square: N rows, M free cells` | An instrument or the numeraire is free, or a row is missing. Count free cells against active rows of the period and fix the closure in the template (the `INSTRUMENTS` tuple), not the solver. `tests/family/test_newton_family.py::test_not_square_raises` shows the case. |
| Recorder fails on a block | It records `+ - * / ** neg sqrt log exp`, `math.prod` and `sum`. Rewrite the block with those; never fall back to Pyomo. |
| The no-Pyomo test fails on `"pyomo" in sys.modules` | The recorder imports `pyomo.environ`. Assert the `_spies()` counts (0 ConcreteModel, 0 PyomoNLP, 0 identify_variables) instead. |
| The second run of one template gives different numbers | `build()` reused arrays. Record fresh on every call: `build_arrays(self.create_model(...), ...)` inside `build()`, nothing cached on the template. |
| Parity fails at 1e-9 but Pyomo is the same distance from the reference | The gap is the reference's precision, not the port: report both measured gaps to the owner (step 9); do not loosen the tolerance yourself. |
| Only one shock reference exists (one `experiment` in the step 2 listing) | Stop and ask the owner for a recorded run of each missing shock: they run GAMS or GEMPACK and record it with `scripts/dev/write_source.py`. Do not run GAMS, do not reuse one reference for another shock, and do not call parity done on one shock. Meanwhile finish the rungs that need no new reference. |
| A shock does not move the model (the moves test fails, or `shock` equals `base`) | The shock never reached the arrays: the instrument name is wrong, it is not in `INSTRUMENTS` (so not fixed and exogenous), or the shock step does not write it. If the reference's `shock` also equals its `base`, the reference run is the no-op: tell the owner. |
| Family tests all skip and pytest exits 0, or `import jax` fails | jax is the `family` extra, not in `uv sync --dev`. Run `uv sync --dev --extra family` and check the line says `passed`, not `skipped`. |
| Tests import old code | You ran a Python from another checkout. Run through `uv run` from the worktree root. |
| `--refresh-files` removes test files from `.github/test_files_python.txt` | It collects the tests and a file that skips drops out: `tests/family/` files without jax (22 files), and those with `pytest.importorskip("mumps")` (`test_altertax_on_core.py`, `test_mar246_headers_golden.py`, `tests/compare/test_gtap7_side_golden.py`: no pymumps in the local venv, CI installs it). It also ignores `--suite` and rewrites both lists. Undo it with `git checkout` and add your lines by hand (step 12). |
| `PyomoTimeCapExceeded: The Pyomo run passed its time cap` | The large dataset ran on Pyomo (ADR-0014). Run it with `backend="family"`; keep Pyomo for the small datasets (step 9 measures the large ones on the family backend only). `EQUILIBRIA_ALLOW_LARGE_PYOMO=1` only for an exception the owner approved; never raise `EQUILIBRIA_PYOMO_MAX_MINUTES` to make a run pass. |
| Commit fails once | pre-commit runs `ruff --fix` and `ty`: re-add and commit again after reading what it changed; guard `Optional` attributes in tests. |

## Stretch 1: original code to blocks

Use the `gams-to-blocks` skill (`.agents/skills/gams-to-blocks/SKILL.md`): it builds the template from blocks on Pyomo and reaches cell parity with the original GAMS run, for the baseline and several shocks, with the owner's tolerances. For a GEMPACK model (a linearised TABLO, HAR data, Command files) use `gempack-to-blocks` (`.agents/skills/gempack-to-blocks/SKILL.md`): the same parity, against the recorded GEMSIM runs in every closure. Each hands the template back here. Start at step 1 above once its parity tests pass; for a parity gap on a GTAP or other template see `equilibria-parity-debug` and `xmodel-parity`.

## Claude Code tips

- Use a subagent to map an unfamiliar template; keep the ladder results in your own context.
- `superpowers:test-driven-development` fits steps 5 to 11: write each rung's test first.

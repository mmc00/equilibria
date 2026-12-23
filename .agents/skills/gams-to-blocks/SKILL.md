---
name: gams-to-blocks
description: Use when building an original GAMS CGE model that equilibria does not have as a blocks template on Pyomo, or when a blocks port of a GAMS model does not match its recorded run in the baseline or in a shock. Ends with the handoff to port-to-jax.
---

# Build a GAMS model as a blocks template (stretch 1)

Stretch 1 of two: original GAMS code to an equilibria blocks template on Pyomo, equal to the recorded GAMS run in every cell, for the baseline and for several shocks. Stretch 2 (blocks to JAX) is `port-to-jax`. The reference decides (ADR-0008): when Python and GAMS disagree, Python is wrong until shown otherwise. The worked example is MANAGE-WB Ghana, one year (`src/equilibria/templates/manage/`, `tests/templates/manage/`); the smallest complete model is `simple_open`.

References, loaded only when a step points at them:
[reading GAMS's instance and the residual harness](references/convert-and-harness.md),
[a shock that does not converge](references/shock-nonconvergence.md),
[traps seen in the MANAGE port](references/traps.md).

Rules that hold in every step: never loosen a tolerance, a floor or an exclusion (the owner sets them after you measure); never run GAMS without the owner's prior OK, and then only in a scratch copy of the model with `scripts/dev/write_source.py` recording the run; reuse shared blocks first (ADR-0001, 0003, 0004, 0005, 0006); no `git push`. A Pyomo run stops at 3 minutes (ADR-0014): debug on Pyomo with the small datasets, and measure a large one only on JAX after the handoff to `port-to-jax`.

## Steps

1. Plan with the owner, then record the references. Read the original model; agree in writing (a) the shock list, at least three on different instruments (a trade tax, a domestic tax, a world price or productivity, a closure swap), (b) the unit system, (c) the follow-ups (another country, several years, any shock left out). Ask for the baseline run with CONVERT output (dictionary and scalar model at the start and at the solution) and one run per shock, each recorded with `write_source.py` under its own dataset name.
   ```bash
   uv run python -c "from equilibria.sources import iter_sources; [print(r.path, r.tool, dict(r.variant)) for r in iter_sources() if r.kind == 'result' and r.dataset == '<dataset>']"
   ```
   Check: the listing has the baseline and one run per shock on the list, and the owner confirmed the list. No CONVERT output: stop and ask the owner to rerun GAMS with it. A shock run is missing: write the run script and hand it over, or run it with the owner's OK in a scratch copy.

2. Check the reference files themselves, every symbol type, before porting.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_data.py tests/templates/manage/test_convert.py
   ```
   Check: for each GDX symbol type (sets too) the symbol table's record count equals the elements the reader returns; `read_variable_values` is not empty. Copy the shape of these tests for your model (`references/convert-and-harness.md`, "Reference traps").

3. Read GAMS's instance and name the columns. Count rows per family from the dictionary, list which switches, `$` conditions and set subsets make a family active, and print one CONVERT row per family with `xN` replaced by names.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_names.py
   ```
   Check: the rows per family total the dictionary's N, a name dictionary (GAMS name, Python name, domain, unit) exists, and every name in a domain is checked against the GDX's sets. Grep the reference for `kill=`, `.lo = -inf` and assignments between solve and unload.

4. Build the residual harness at GAMS's points (`references/convert-and-harness.md`). Evaluate CONVERT's rows in Python at the start point, the solution and a shaken point, in solve units, with a single conversion place.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_residuals.py tests/templates/manage/test_rescale.py
   ```
   Check: the harness reproduces the benchmark residuals GAMS's own run reports and is at its floor at the solution; the unit table holds over every fixed cell and every CONVERT column.

5. Write the blocks one group at a time, shared blocks first. For each group: an instance test, residuals at the three points against GAMS's own rows, and a mutant that must fail, all before any solve.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_production.py
   ```
   Check: per group (copy this file's shape), row sets equal the dictionary's family by family, our rows equal GAMS's rows at start, solution and shaken point to the recorded floor, a mutant fails. A model-specific block exists only where no shared block fits, with a comment saying why.

6. Assemble the square system and the start point. Pin free cells no row reads, carry the closure as fixed cells, write the start rules, and put every year's fixed set in data.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_square.py tests/templates/manage/test_start_point.py
   ```
   Check: free cells read by rows equal CONVERT's columns, rows equal columns, and every row equals GAMS's own at the start point. Plan the `PENDING` entry in `core/door.py` for the template now (`references/traps.md`).

7. First solve, with a hard stop. Measure build time, memory and size without solving, then stop and give the owner the numbers; solve only with their OK on time and memory, once. A Pyomo run past 3 minutes stops with `PyomoTimeCapExceeded` (ADR-0014): solve the smallest dataset here, never a large one.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_manage_gams_parity.py
   ```
   Check: you reported the estimate and the owner said go; the solver says optimal within their caps and a second run is identical (a no-leak test).

8. Parity and tolerance. Compare the baseline cell by cell, measure the worst gap per year and variable, and give the table to the owner, who sets the tolerance and every exclusion with its reason. A near-zero variable (like `walras`) is shown, never decided: measure it, stop, and let the owner choose an absolute floor or an exclusion (no xfail of your own: it is an exclusion).
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_manage_gams_parity.py
   ```
   Check: every cell passes at the owner's tolerance, each exclusion names its reason and the owner's OK, and `git diff -- src/equilibria/compare/maps` shows no change to a shared map you did not agree.

9. Shocks, one by one, from the agreed list (`references/shock-nonconvergence.md`). Each shock is data in the shock block with its own recorded run; a closure swap is an `@overwrite` block. For each: a parity test over every cell, a moves-the-model test, and the economic check (no quantity or price changes sign, apart from balances GAMS's own run changes). A shock that fails in one solve follows that file's order: reference point in our rows, row scaling, `newton_tr`, then steps by a reference-free rule.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage/test_manage_shocks.py
   ```
   Check: every shock on the list matches its run in every cell at the owner's tolerance, a wrong shock size fails that shock only (revert it), a no-op shock fails the moves test, no sign changes. A step count is final only when the PR's Linux CI passes; if it fails there, raise the steps by the same rule and tell the owner.

10. Docs, spec, door, CI groups. Door per ADR-0012 or a `PENDING` entry with a ticket; guide entry in `docs/site/guide/templates.md`; domain words in `docs/glossary.md`; every follow-up from step 1 as a ticket; new test files in the CI groups.
    ```bash
    uv run python scripts/dev/plan_test_groups.py --refresh-files
    git diff .github/test_files_python.txt
    ```
    If the diff has a `-` line, restore it (`git checkout -- .github/test_files_python.txt`) and add your files by hand, sorted. Then, with everything committed, `uv run python scripts/dev/spec_tools.py check-pr --base origin/main --labels ""`. Check: only `+` lines for your files, `check-pr` has no failure, unique test basenames.

11. Hand off to `port-to-jax` (stretch 2), with the template, the shock list and runs, the tolerances the owner set, and the step counts found in step 9.
    ```bash
    uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/manage
    ```
    Check: the template's whole suite passes at a clean commit (quote `git rev-parse --short HEAD` with the result) and the handoff lists the follow-ups still open.

## Errors

| Failure | Fix |
|---|---|
| The reader returns `{}` for most variables with no error | It stopped at an empty label `''` and dropped later records. Compare the symbol table's record count with the elements read, for every symbol type; fix the reader, then rerun the survey over the repo's GDX. |
| A set reads 1 of 16 elements | Elements with text store a number token, not a one-byte marker. Fix the set decoder; keep 1-D sets as lists, since GTAP's own writer duplicates elements. |
| The residual harness passes but a family has more or fewer rows than the dictionary | A `$` condition was misread. Compare each family's index set with `instance(read_dict(...))`; residual tests only see cells that exist. Add an instance test. |
| One corner of a table is off by a constant factor (2,529) | The variable is rescaled for part of its domain. Read the CONVERT coefficient of one row in that corner, fix the table from the file with a generator, add a mutant that drops the rescale. |
| A row is nonzero by exactly 2x or has the wrong sign at the shaken point only | Pyomo moved a constant or reordered two bare variables. Write `0 =e= x` as `-x == 0` and `v == w` as `v - w == 0`. The start point alone hides it. |
| A row is 1.0 at the base year and 0 in the other year | A parameter has fewer year records than its siblings (`p_gammaFundF` 2014 only). Find the missing year in the `.inc` files and read it at the solve year; do not edit the block. |
| An equation over `(inst, inst)` has zero rows | The Pyomo backend reuses the first index's values for a repeated domain (MAR-265). Use an alias set, add a row-count test, ticket the backend. |
| A free cell is in the model but in no CONVERT column, or a fixed cell is missing a row | A killed bound (`kill_equ.inc`) or a cell no row reads. Compare free cells read by rows with the CONVERT columns; fix at the start level or count the killed-bound cell as fixed. |
| 4 cells differ from the GDX and no row reads them | GAMS set them before the solve, not after. Find the last assignment (`resLastYear`, init include) and add it to the start step; any exclusion needs the owner. |
| Parity fails on one cell by 1e-4 while all rows hold | A badly conditioned cell in the reference. Plug the GDX point into the rows, finite-difference the cell, divide by GAMS's row scale; show the owner and stop until they decide (a floor, an exclusion or a tighter rerun). |
| Parity fails on one shock by a large amount | Do not call it a second root yet. Evaluate the reference's point in your rows, then run the three checks of `references/shock-nonconvergence.md`, "Two roots" (value identities, relative residuals, Walras), at both points. Any failure is a false convergence or a bug. |
| IPOPT is infeasible on a shock GAMS solves | GAMS divides rows by a lagged level. Follow `references/shock-nonconvergence.md`: reference point, row scaling, `newton_tr`, then steps. Not IPOPT options. |
| A step count passes locally and fails on Linux CI | IPOPT's path differs by platform. Raise the count by the same reference-free rule (fewest steps, no sign change) and tell the owner. |
| `test_data_tree` or a test collection fails on a new file | A scratch script wrote into a recorded result folder, or a test basename already exists under `tests/`. Remove the stray file; prefix the new test with the model name. |
| `check-doors` rejects the template at commit | A `ModelTemplate` needs a door or a `PENDING` entry in `core/door.py` plus the list in `tests/core/test_door_contract.py`. Add both with the ticket. |
| `--refresh-files` removes lines from the CI lists | It drops files that skip locally. `git checkout` the lists and add your files by hand, sorted. |
| `PyomoTimeCapExceeded: The Pyomo run passed its time cap` | A large dataset on Pyomo (ADR-0014). Debug on a small dataset; measure the large one on JAX after the handoff (`port-to-jax`). Set `EQUILIBRIA_ALLOW_LARGE_PYOMO=1` only for an exception the owner approved; never raise `EQUILIBRIA_PYOMO_MAX_MINUTES` to make a run pass. |
| `spec_tools.py check-pr` prints nothing | It diffs `base...HEAD`; uncommitted work has no diff. Commit, then run it. |

## Claude Code tips

- One subagent per block group once the harness exists; each reports with the test output, not a summary.
- The implementing agent may stall on long streams: commit early and keep a report file.
- `superpowers:test-driven-development` fits steps 4 to 6: the residual test comes before the block.

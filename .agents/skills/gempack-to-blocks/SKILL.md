---
name: gempack-to-blocks
description: Use when building an original GEMPACK CGE model (a linearised TABLO file, HAR data and Command files) that equilibria does not have as a levels blocks template on Pyomo, or when a blocks port of a GEMPACK model does not match its recorded GEMSIM runs in a cell, a closure or a shock (a variable off while the rest match, a closure that looks like the other, a shock that goes the wrong way). Ends with the handoff to port-to-jax.
---

# Build a GEMPACK model as a levels blocks template (stretch 1)

Stretch 1 of two: a linearised TABLO model to an equilibria blocks template on Pyomo, in levels, equal to the recorded GEMSIM runs in every cell, in every closure and for several shocks. Stretch 2 (blocks to JAX) is `port-to-jax`; the GAMS sister of this skill is `gams-to-blocks`. The worked example is Horridge's SIMPLE: `src/equilibria/templates/horridge_simple/`, `tests/templates/horridge_simple/`, `scripts/horridge_simple/` (a TABLO emulator and a measurement script), and the archived design `specs/templates/horridge_simple/changes/archive/2026-12-01-simple-levels-template/`.

References, loaded only when a step points at them:
[TABLO shapes to levels forms and blocks](references/tablo-shapes.md),
[GEMPACK reference files and Command-file forms](references/gempack-files.md),
[cross-injection and the step emulator](references/cross-injection.md),
[traps seen in the SIMPLE and GTAPCOUR ports](references/traps.md).

## Rules (every step)

- **The reference decides** (ADR-0008): when Python and GEMSIM disagree, Python is wrong until shown otherwise.
- **Cross-inject before explaining.** No gap is explained ("path dependence", "solver noise", "float32", "GEMSIM is inaccurate") before (a) the reference is put into our rows, (b) ours is put into the TABLO through a step emulator, and (c) a second start or solver gives the same point. The words come after that evidence, never before.
- **Never loosen** a tolerance, a floor or an exclusion, and never add an xfail: you measure, the owner sets them.
- **No circular tests**: closure cells, shock cells and reader output are typed by hand from the Command file and the HAR, never built by the code under test.
- **No "done"** without a run at a clean commit with its SHA (`git rev-parse --short HEAD`), over every closure and every shock, not the baseline alone.
- **Prove a fix with the test that failed**, scoped (`uv run pytest tests/templates/horridge_simple/test_cmf.py`), plus the fast files of its group. The whole template folder takes about 15 minutes (the d050 and d100 parity files are not marked `slow`; d100 alone is about 11): run it once, in step 10, in the foreground, never to check a one-line fix.
- **Pyomo runs stay under 3 minutes** (ADR-0014): debug on Pyomo with the small datasets; measure a large dataset only on JAX, after the handoff to `port-to-jax`. Past 3 minutes a Pyomo run stops with `PyomoTimeCapExceeded`.
- Never run GEMPACK (TABLO, GEMSIM, sltoht) without the owner's prior OK; a missing run means stop and ask. Reuse shared blocks first (ADR-0001, 0003 to 0006). No `git push`.

## Steps

1. **Inventory and references.** List the TABLO statements (sets, coefficients with Read, Formula, `(initial)` and Update; variables, marking the `(change)` ones; equations), each Command file's closure (`Exogenous` lines plus `swap` lines) and shocks, and the headers of every file in each result folder (`references/gempack-files.md`). Agree with the owner the shocks (at least three, on different instruments), the closures and the dataset sizes.
   ```bash
   uv run python -c "from equilibria.sources import iter_sources; [print(r.path.name, dict(r.variant)) for r in iter_sources() if r.dataset == 'horridge_simple' and r.tool == 'gemsim']"
   uv run python -c "from equilibria.sources import reference; from equilibria.babel.har.reader import read_har; p = reference('horridge_simple', 'gemsim', experiment='prod_fixcap'); [print(f.name, [str(h.coeff_name).strip() for h in read_har(f).values()]) for f in sorted(p.glob('*.har'))]"
   ```
   Check: every agreed run is found by `reference(...)`, the owner confirmed the list, and you named the reference file per check (usually `sl4dump.har` for the variables and `updated.har` for the values, not `solution.sl4`). A run is missing: write its Command file and hand it over.

2. **Shapes.** Classify each equation with the shape table (`references/tablo-shapes.md`): price index, CES demand, Cobb-Douglas, Leontief, value total, Divisia aggregate, identity. Read the Formula and Update statements behind every coefficient: a Formula coefficient is recomputed each step, so a value-weighted sum over it is a Divisia index. List the hard-coded constants (they become named parameters), the `ID01` guards, σ = 0 and σ = 1 in the data, the sign of every base level, and every shifter's direction against the block's convention.
   ```bash
   grep -n -i -E "^ *(equation|formula|update|coefficient|read|variable)|ID01|\(initial\)|\(change\)" data/horridge_simple/simple.tab
   uv run python -c "from equilibria.templates.horridge_simple.data import load_simple; d = load_simple('horridge_simple'); print(d.sigma, (d.factor == 0).sum(), (d.use == 0).sum())"
   ```
   Check: every equation has a shape, a levels form and an index domain in one table, and the table lists the constants, guards, σ = 0/1 cells, negative base levels (SIMPLE: `BTOGDP`) and reciprocal shifters (SIMPLE: `afac`).

3. **Scratch solve.** Before any block, write the whole levels system in numpy and solve it with `scipy.optimize.least_squares` on the smallest dataset, for every run (in your scratchpad, not the repo: about 250 lines, about 1 s per run for SIMPLE). Base prices 1, so every parameter is a value share of the HAR. Compare every variable with the reference file of step 1.
   ```bash
   uv run python -c "from equilibria.templates.horridge_simple.parity import reference_changes, gemsim_accuracy; r = reference_changes('horridge_simple', 'prod_fixcap'); print(gemsim_accuracy('horridge_simple', 'prod_fixcap')); print(sorted(r), r['xgdp'])"
   ```
   Check: the base residual is at round-off (SIMPLE: 7e-15), and each variable's worst gap is within GEMSIM's own accuracy (its console's "accurate to N figures"; SIMPLE: 4e-6 points) or is flagged. A flagged variable goes to step 8 now, not to an explanation.

4. **Blocks by index domain, then form.** Match each shape to a shared block by its index domain first (SIMPLE's Armington is per good and user, so `CESTree` with every local user as owner, not `ArmingtonDual`), its form second. List each block's gaps: σ = 1, the shifter convention, a price with no owner. A shared-block change proves the other models do not move.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/horridge_simple/test_horridge_blocks_at_base.py tests/blocks/test_ces_tree.py
   ```
   Check: each block's rows hold at base, a σ = 1 parent uses the Cobb-Douglas branch and its shares-sum guard, and after a shared-block change the other models' suites pass (MANAGE about 5 minutes: plan for it). A model-specific block says in its docstring why no shared block fits.

5. **Closures and squareness.** Build the fixed set of each closure from the Command file: `Exogenous` cells, then each `swap A = B` makes A exogenous and B endogenous, cell by cell. Fix the zero-data cells by `ID01` rules from the share tables, and drop the row of a free zero cell that would sit at its bound.
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/horridge_simple/test_cmf.py tests/templates/horridge_simple/test_closure_fixed.py tests/templates/horridge_simple/test_model_at_base.py
   ```
   Check: the closure test holds literal expected cells per closure (fixcap and mobcap differ by the swapped cells), and free = rows = structural rank in every closure on every dataset. No Walras slack unless a row is shown redundant: GEMPACK closures are square.

6. **Shocks.** Read them from the Command file with each instrument's kind (percent, reciprocal, change); `uniform` over a set name or over every cell; names case-insensitive. The level is `prior * (1 + pct/100)`. Walked in K steps, GEMSIM moves the shocked level by equal amounts per step (`prior + k*Δ`), not equal ratios: the end point is the same, the sums along the path (Divisia reports, a welfare decomposition) are not (GTAPCOUR: `steps.apply_shock_levels`).
   ```bash
   uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/horridge_simple/test_horridge_exercise.py
   ```
   Check: `check` starts feasible and takes no Newton step, a shock moves only the shock period, and a shock on an endogenous cell, a no-op shock and a shock on a post-solve variable raise.

7. **Measure, no tolerance.** Run every run on every dataset, one large run at a time, under the owner's caps on time and memory; never two large datasets in parallel on the Mac. A dataset whose Pyomo run passes 3 minutes is measured on JAX after the handoff (ADR-0014), not on Pyomo. Compare against our own solved `check` period, not the raw data. Exclude cells by their base (data) level only, and count them. Where cells move by hundreds of percent, also measure the reference against itself: a second GEMPACK program (RunGTAP's exe on the VM) and finer Gragg steps, as scratch runs; their spread is the floor no tolerance can go under (GTAPCOUR: 2.3e-4 points, about 1e-6 of the level).
   ```bash
   uv run python scripts/horridge_simple/measure_gemsim_gap.py --all --only horridge_simple --max-seconds 120 --max-rss-gb 2 --out <scratchpad>/measurement.md
   ```
   Check: a table of the worst gap per run (points, relative, values) with time and memory, written at a clean SHA, the excluded cells counted per variable, and no NaN anywhere (a NaN gap raises).

8. **Cross-inject before explaining** (`references/cross-injection.md`). For each unexplained gap: the reference in our rows, ours in the TABLO through a step emulator (an ODE in log levels, Gragg's midpoint, Updates exact), and a second start.
   ```bash
   uv run python scripts/horridge_simple/tablo_emulator.py horridge_simple/prod_fixcap --path 16,32
   ```
   Check: the emulator reproduces GEMSIM to its accuracy (SIMPLE: 2.3e-6 points), our path's TABLO residual falls 4x per halving, the second start lands on the same point, and the report says which side owns each gap with those numbers.

9. **Tolerance, docs, CI.** Hand the step 7 table and the step 8 evidence to the owner, who sets the tolerance; write the evidence next to the number (`parity.TOL_VALUES` is the pattern). The owner may judge percent cells on their level (`1 + x/100`) where 1e-4 points is under the reference's float32 figures (GTAPCOUR's `TOL_REL`), and may hold a cell to its own bound (`CELL_EXCEPTIONS`) until JAX can walk finer steps. Then the parity tests, the CI groups, the codecov component, the docs (guide entry, glossary words), the door (ADR-0012) or a `PENDING` entry, and the spec sync and archive.
   ```bash
   uv run python scripts/dev/plan_test_groups.py --suite python --refresh-files
   git diff .github/test_files_python.txt
   uv run python scripts/dev/codecov_components.py
   uv run python scripts/dev/spec_tools.py check-pr --base origin/main --labels ""
   ```
   Check: the diff has only `+` lines for your files (restore any `-` line and add yours by hand, sorted), test basenames are unique under `tests/`, `.github/codecov.yml` has the new area, `check-pr` has no failure against `origin/main` (commit first: it diffs `base...HEAD`; a worktree may have no local `main`), and the plan fits `max-groups` (`--explain`).

10. **Handoff to `port-to-jax`.** Pass on the template, the runs and closures, the owner's tolerance with its evidence, and the post-steps with no levels row (SIMPLE: the Divisia `xgdp`).
    ```bash
    uv run pytest -q -p no:cacheprovider -o addopts= tests/templates/horridge_simple tests/core/test_door_contract.py
    git rev-parse --short HEAD
    ```
    It takes about 15 minutes (d100 about 11, 1.3 GB): say so to the owner before starting it.
    Check: the suite passes at a clean commit (quote the SHA with the result, a failing one too), and the handoff names the template, the runs, the tolerance and each post-step, and the follow-ups still open.

## Errors

| Symptom | Cause | Fix |
|---|---|---|
| `ZeroDivisionError` or NaN building a CES price | σ = 1 in the data: the CES dual divides by `1 - σ` | Use `CESTree`'s Cobb-Douglas branch (`prod (p/λ)^α`), valid only when the parent's shares sum to 1; keep the build-time guard that refuses other shares. Test it against the CES at σ = 1 ± 1e-6. |
| One variable is off (1e-3 to 1e-1 points) while every other matches to 1e-6 | Its levels form is wrong: a `V*x = sum V_i*x_i` row whose weights are a Formula recomputed each step is a Divisia index, not a Laspeyres sum | Cross-inject first (step 8). Then compute it as a chained Tornqvist over K solves along the shock (`steps.divisia_xgdp`, error falling 4x per doubling of K), or ask the owner to exclude it. A plain sum is exact only if the weights' ratios cannot move (one price for all). |
| A huge gap (thousands of points) on a cell whose base is 0 | A zero-base cell compared as a percent: the exclusion read the solved `check` level (6e-23), not the data | Exclude by the `base` (data) level, count the excluded cells per variable, and test the count with literal numbers. Also fix the zero-data cell at 0 and drop its row (the ID01 guard, `template.fix_zero_data_cells`), so the solve cannot move it at all. |
| An `afac` (or other shifter) shock moves output the wrong way; other shocks match | The block's shifter is the reciprocal of the TABLO's (`CESTree` divides the price by λ, the TABLO multiplies by A) | Keep the TABLO's instrument and a link row `LAM * AFAC = 1`; check the direction algebraically for every shifter in step 2. |
| The fixcap runs give exactly the mobcap numbers | The `swap` was applied backwards or not at all | `swap A = B`: A becomes exogenous, B endogenous; A must be endogenous and B exogenous before, else raise. The closure test types the expected cells by hand. |
| `read_sl4_changes` reports "not decoded" for swapped variables, or `read_sl4_levels` raises `KeyError` | `solution.sl4` cannot place partly exogenous variables and a linear TABLO has no levels | Read `sl4dump.har` (one header per variable, every cell) and rebuild levels as `check * (1 + x/100)`. |
| `check` takes IPOPT iterations instead of none | A free zero cell with a row (no exports, no imports) sits at its lower bound 0 and IPOPT pushes it off | Fix the cell at 0 and drop its row: that is the `ID01` guard. Test "0 iterations" as inf_pr < 1e-12 at start and every step < 1e-12. |
| A run passes with a broken model, or the worst cell is blank | A NaN gap: `abs(nan) > x` is False | Every max-of-abs tracker raises on NaN, naming the cell; test it with a NaN in our model. |
| The emulator disagrees with GEMSIM and with ours, the same way | The emulator is wrong (a copy-paste row, a coefficient frozen instead of updated) | Find the row in the emulator; it is right only once it reproduces GEMSIM to GEMSIM's accuracy. |
| A relative TABLO residual of 0.04 on a row that does not move | The row's scale is round-off (2e-14/5e-13) | Floor the scale at 1e-8 of the largest row's before dividing. |
| CI: test collection fails on a new file | A test basename already exists under `tests/` | Prefix the file with the model (`test_horridge_*.py`). |
| CI: `tests/scripts/test_codecov_components.py` fails after a new area | `.github/codecov.yml` lacks the area's component | Add the area to `specs/areas.toml`, run `scripts/dev/codecov_components.py`, commit the result. |
| CI: `ty` rejects `np.asarray(a).any(axis=1)` indexing | `.any(axis=)` is typed as a union of bool and ndarray | Wrap it: `np.asarray(np.asarray(a).any(axis=1))`. |
| CI: the planner cannot fit the suite | A large dataset pushed the python groups past `max-groups` | Check with `plan_test_groups.py --explain`; mark the largest runs `slow` or ask the owner to raise `max-groups` in `tests.yml`. |
| CI: a job dies with `Illegal instruction` inside jax import | A runner CPU lacks an instruction jax's wheel needs; not your change | Confirm the crash is in the import and the same job passes on `main`, then `gh run rerun <run-id> --failed` once; if it repeats on the same test, read the log as a real failure. |
| End-point cells match GEMSIM but a welfare decomposition or Divisia report is about 1 % off in the large-shock runs (GTAPCOUR: CNTqimisr 20.4757 against 20.7713) | The shock is walked in equal ratios per step; GEMSIM walks equal amounts of the level | Walk `prior + k*Δ` (`gtapcour/steps.py`); the end point does not move, the path sums do. Prove it on the worst run before any other change. |
| A path-sum cell (qxw, qiw) is past the bound, and falls about 4x when K doubles | Our own step error, not GEMSIM's | Raise K for those runs (`parity.STEPS`); past the 3-minute Pyomo cap, the owner may hold the cell to its own bound on Pyomo and drop it on JAX at finer steps (GTAPCOUR: qiw(sgp,MOR), 1.2e-3 at 8/16, 7e-5 at 16/32). |
| Cells that move by hundreds of percent fail 1e-4 points while their level gap is about 1e-6 | Two floors on GEMPACK's side: sl4dump.har holds float32 (one unit in the last place is 3e-5 points at 500 %, 2.4e-4 at 3714 %), and GEMPACK's own step error, often ten times larger (GTAPCOUR: 5.4e-3 points at 20-40-60 on a +3714 % cell) | Compare the gap with that unit first: a gap well over it is step error, not float32. Double our K: a gap that falls about 4x is ours (raise K). If it does not move, measure GEMPACK against itself at finer Gragg steps and with a second program (step 7), and give the owner the spread; never loosen the bound yourself. |
| The family build raises `KeyError: ()` on a closure cell | The Command file names a variable with no index, our variable has a domain (GTAPCOUR: `cgdslack`) | It is the whole variable, as Pyomo's `fix()` on an indexed component: pass it as a whole variable to `build_family`. |
| CI: every job that installs solvers dies after about 1.5 minutes with `curl: (7) Failed to connect to pages.cs.wisc.edu` | PATH's download host is down; not your change | Check it from the Mac (`curl -sS https://pages.cs.wisc.edu/`); rerun the failed jobs once it answers. |
| `PyomoTimeCapExceeded: The Pyomo run passed its time cap` | A large dataset on Pyomo (ADR-0014) | Debug on a small dataset; measure the large one on JAX after the handoff (`port-to-jax`). `EQUILIBRIA_ALLOW_LARGE_PYOMO=1` only for an exception the owner approved; never raise `EQUILIBRIA_PYOMO_MAX_MINUTES` to make a run pass. |
| Checking a one-line fix takes over 10 minutes | The whole `tests/templates/<model>` folder was run, d050 and d100 parity included | Stop it; run the file that failed and the fast files of its group. The full folder runs once, at step 10. |
| A test number typed from memory is wrong (GDP 474 vs 454) | A hand value is a hypothesis | Compute it once from the HAR, then type it into the test. |

## Claude Code tips

- Keep the scratch solve and any emulator in the scratchpad until they prove reusable; promote an emulator to `scripts/<model>/` only with the owner's OK.
- One subagent per block group once step 3 has the levels forms; each reports with the test output.
- `superpowers:test-driven-development` fits steps 4 to 6: the rows-at-base test comes before the block.

# A camera on the core driver (MAR-218) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let any run on the core driver be photographed, so the frozen Pyomo photos and the GTAP period snapshot can be retaken, and give every Pyomo template a prep snapshot.

**Architecture:** A `Camera` protocol and a context variable in `core/camera.py`; the driver and `Exercise` shoot named points, and GTAP's solver code shoots its own points through `camera.current()`. Two cameras use it: `PhotoCamera` (the old photo layout, read by the family tests unchanged) and `SnapshotCamera` (component hashes, any Pyomo template). `regen_photos.py` comes back on the core.

**Tech Stack:** Python 3.12 via `uv run`, Pyomo, pytest; the MUMPS env `/opt/homebrew/envs/eq-mumps/bin/python` for photo runs.

**Spec:** `specs/solver/changes/pyomo-camera/design.md`, `proposal.md`, `specs/specs.md`.

## Global Constraints

- Everything committed is English; commits `type(area): what changed (MAR-218)`.
- Without a camera the driver behaves exactly as before; no environment variable switches the camera.
- The driver stays model-free (ADR-0011): it passes the `PeriodModel`, the point name and the period, nothing else.
- Photo file layout unchanged: `<n:03d>_<TAG>_<period>.pkl` with tags `A`, `A2`, `B`, `P`, `<n:03d>_S_<period>.json`, `final.pkl`, `settled.pkl`; the regenerator lowers and gzips names (`photos.stored_name`).
- Photos are compared at 1e-9 relative; B's `con_names`, `var_names`, `incidence`, `forced`, `n_deact`, `n_fixed` must be equal.
- A Pyomo run at most 3 minutes (ADR-0014); only `gtap7_3x3` and `simple_open` are run here. No Bash command may contain the name of the largest gtap7 dataset (hook).
- Every validation run at a clean commit; quote `git rev-parse --short HEAD`.
- New test files go into `.github/test_files_python.txt` by hand, in the file's existing order.
- No push or PR without the maintainer's OK; GTAP gates (`scripts/gtap/run_parity_gates.py`) before the push.

## Review Focus

1. A run that raises inside a period: no camera stays active afterwards (Task 1 test `test_camera_reset_after_exception`).
2. A nested `fly` (GTAP's settle inside `build`) given no camera: it must be photographed by the outer camera and must not shoot `final` (Task 1 `test_nested_fly_keeps_camera_and_skips_final`, Task 2 on gtap7_3x3).
3. A period with no solver (`NOT_SOLVED`) or a failed solve: `solved` is still shot (so the sequence is regular), but `PhotoCamera` writes P only from the solver's own `solve_record` point, never from `solved` (Task 3 `test_no_p_without_solve_record`).
4. The seed or model disk cache hit during capture: the settle would not run and 001/002/`settled` would vanish; the regenerator must turn both off (Task 4 test on the child environment).
5. A snapshot run that reaches a real solver (a solve the fake seam does not cover): it must fail loudly, not call PATH (Task 5 `test_gtap_seam_covers_the_settle`).

---

### Task 1: The camera and the driver's points

**Files:**
- Create: `src/equilibria/core/camera.py`
- Modify: `src/equilibria/core/driver.py` (`fly`, `fly_period`), `src/equilibria/core/exercise.py` (`Exercise.__init__`, `Exercise.run`)
- Test: `tests/core/test_camera.py`

**Interfaces:**
- Produces:
  - `class Camera(Protocol): def shoot(self, point: str, model: PeriodModel | None, period: str | None, **extra: Any) -> None`
  - `def current() -> Camera | None`
  - `def active(camera: Camera | None) -> ContextManager[None]`: sets the camera for the block and resets it on exit (also on an exception); `active(None)` keeps the camera already active.
  - `def depth() -> int`: how many `fly` calls are open (0 outside a run), so only the outermost shoots `final`.
  - Driver points: `"start"`, `"prepared"`, `"solved"` per period with `period=<name>`; `"final"` with `period=None`, shot only by the outermost `fly`.
  - `fly(..., camera: Camera | None = None)`, `fly_period(..., camera: Camera | None = None)`, `Exercise(..., camera: Camera | None = None)`; `Exercise.run` holds `active(self.camera)` over build **and** fly.

- [ ] **Step 1: Write the failing tests** in `tests/core/test_camera.py`, with a `Recorder` camera that appends `(point, period)`:
  - `test_points_in_order_on_simple_open`: `Exercise(SimpleOpenEconomy(), camera=rec).run()` on its default recipe → `rec.points == [("start","base"),("prepared","base"),("solved","base"), ... for each period ..., ("final", None)]`.
  - `test_no_camera_outside_a_run`: after `run()`, `camera.current() is None`; inside a step, `current() is rec`.
  - `test_camera_reset_after_exception`: a recipe whose `before` step raises → `pytest.raises`, then `current() is None`.
  - `test_nested_fly_keeps_camera_and_skips_final`: a step that calls `fly(model, small_recipe)` with no camera → the inner periods' points are recorded by `rec`, and `("final", None)` appears exactly once, last.
  - `test_run_without_camera_is_unchanged`: codes of `Exercise(SimpleOpenEconomy()).run()` equal those with a `Recorder`.
- [ ] **Step 2: Run** `uv run pytest tests/core/test_camera.py -q`. Expected: FAIL (`equilibria.core.camera` missing).
- [ ] **Step 3: Implement** `core/camera.py` (a `ContextVar[Camera | None]` and a `ContextVar[int]` depth) and the points in `fly_period` (`start` before the first `before` step, `prepared` after the last one, `solved` after `_residual`) and `fly` (`final` when `depth()` is 1); `Exercise` stores `camera` and wraps build + fly in `active(self.camera)`.
- [ ] **Step 4: Run** `uv run pytest tests/core -q` and `uv run pytest tests/templates/simple_open -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(core): an optional camera on the driver (MAR-218)`.

### Task 2: GTAP's solver points

**Files:**
- Modify: `src/equilibria/solver/path_capi.py` (the `[nlp-square]` branch after the deactivate/fix loop, before `PyomoNLP`; after the Newton writeback), `src/equilibria/blocks/gtap/factor.py` (after `_settled_check_point(m)` in `calibrate_base`)
- Test: `tests/templates/gtap/test_camera_points.py`

**Interfaces:**
- Consumes: `camera.current()` from Task 1.
- Produces (each only when `current()` is not `None`):
  - `"squared"`: `model=None, period=<most common last index of the constraints>`, extra `pyomo=<ConcreteModel>, constraints=<list>, free_variables=<list>, n_deact=int, n_fixed=int, forced=<list of tuples>`. The same arguments `capture_squared` took at `fdc69936`.
  - `"solve_record"`: `model=None, period=None`, extra `pyomo, code, nit, nfact, trace, residual, method, linsolve, cfg, null_pivots, converged, wall`. The same arguments `capture_solve` took at `fdc69936:src/equilibria/solver/path_capi.py:2721`.
  - `"settled"`: `model=None, period="check"`, extra `settled=<dict>`.

- [ ] **Step 1: Write the failing test** `test_settle_points_come_first_and_final_once` in `test_camera_points.py`, using `Exercise(GTAP(p, closure, base_calibrated=True, ...), gtap_static(base_calibrated=True, solve_check=True), camera=rec)` on `gtap7_3x3` with `EQUILIBRIA_SEED_CACHE_DISABLE=1` and the NLP route (`EQUILIBRIA_GTAP_SOLVE_NLP=1`, as `_solve_shock` in `tests/templates/gtap/test_gtap7_gempack_parity.py:67`). Assert: the first `start` is `base` of the settle, then `check`; `settled` appears once, before the main run's first `start`; every `squared` is followed by a `solve_record` with the same period; `final` appears once, last. Mark it as the existing GTAP tests that need the solver are marked (`needs_path`/MUMPS skip as in that helper).
- [ ] **Step 2: Run** it. Expected: FAIL (no `squared`/`solve_record`/`settled` points).
- [ ] **Step 3: Implement** the three shoots at the places listed, payloads as above.
- [ ] **Step 4: Run** the test and `uv run pytest tests/templates/gtap -q -k "3x3 and not slow"`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(gtap): solver points for the camera (MAR-218)`.

### Task 3: PhotoCamera

**Files:**
- Create: `src/equilibria/family/photo_camera.py`
- Modify: `src/equilibria/family/prep_capture.py` (docstring: writers live in `photo_camera`)
- Test: `tests/family/test_photo_camera.py`

**Interfaces:**
- Consumes: Task 1 points; Task 2 points; `prep_capture.Photo`, `_vars`, `_rows`, `final_photo`.
- Produces: `class PhotoCamera(Camera): def __init__(self, out: Path)`. Writes raw names in `out`:
  - `start` → `n += 1`, `Photo("A", n, period, _vars(m, None), _rows(m))` to `<n:03d>_A_<period>.pkl`;
  - `prepared` → `A2` of the same `n`;
  - `squared` → `B`, same fields as `capture_squared` at `fdc69936`;
  - `solve_record` → `P` (`_vars(pyomo, period_of_last_B)`, rows `{}`) and `<n:03d>_S_<period>.json` with the keys of `capture_solve` at `fdc69936` (`n, period, code, converged, nit, nfact, residual, method, linsolve, trace_f_inf, trace_f_scaled_inf, tr_env, mumps_env, gmin, icntl, null_pivots, wall_s`);
  - `settled` → `settled.pkl`; `final` → `final.pkl` = `final_photo(m, n)`.
  - `m` is `model.pyomo` (a Pyomo period model is required; raise `TypeError` naming the model type otherwise).
  - Pickle protocol 5.

- [ ] **Step 1: Write the failing tests**:
  - `test_writes_the_old_layout`: a run of Task 2's exercise with `PhotoCamera(tmp_path)` → files `001_A_base.pkl`, `001_A2_base.pkl`, `002_B_check.pkl`, `002_P_check.pkl`, `002_S_check.json`, `final.pkl`, `settled.pkl` exist, and `prep_capture.pairs(tmp_path)` returns one (A, B) per B.
  - `test_no_p_without_solve_record`: a period with no solver gets A and A2 but no P/S.
  - `test_rejects_a_family_model`: `PhotoCamera.shoot("start", <family model>, "base")` raises `TypeError`.
- [ ] **Step 2: Run** `uv run pytest tests/family/test_photo_camera.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `photo_camera.py`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(family): a photo camera in the old photo layout (MAR-218)`.

### Task 4: The regenerator, and proof it reproduces the frozen photos

**Files:**
- Create: `scripts/family/regen_photos.py` (from `git show c04b38a1^:scripts/family/regen_photos.py` and `capture_prep.py`, merged into one script)
- Modify: `src/equilibria/family/photos.py` (`FROZEN`, `_regen_hint`, module docstring: photos are retaken with `regen_photos.py`)
- Test: `tests/scripts/test_regen_photos.py`

**Interfaces:**
- Consumes: `PhotoCamera`; `photos.VARIANTS`, `photo_dir`, `stored_name`; `fingerprint.model_print`; `scripts/dev/write_source.py` record format.
- Produces: CLI `regen_photos.py --dataset <ds> [--dataset ..] | --all [--root <data root>] [--no-gates] [--variant <closure tag>]`. For each variant: a child process (same interpreter) runs the `_solve_shock` exercise with `PhotoCamera(<folder>.tmp)`; env of the child: the `NEWTON_MUMPS` dict of `scripts/gtap/perf_budget_*.py` (import it by glob, never by name), `EQUILIBRIA_GTAP_TR_LINSOLVE=mumps`, `EQUILIBRIA_SEED_CACHE_DISABLE=1`, `EQUILIBRIA_GTAP_MODEL_CACHE` removed. Then gzip with stored names, `keep="gate"` drops all but `final`, `settled` and S files, write `model_print.json` and `source.yaml`, swap the folder in, and (unless `--no-gates`) run the `pyomo_solve` parity cases of the datasets.
- `def child_env(base: Mapping[str, str]) -> dict[str, str]` (testable).

- [ ] **Step 1: Write the failing tests**:
  - `test_child_env_turns_caches_off`: `child_env({"EQUILIBRIA_GTAP_MODEL_CACHE": "x"})` has no `EQUILIBRIA_GTAP_MODEL_CACHE`, has `EQUILIBRIA_SEED_CACHE_DISABLE == "1"` and `EQUILIBRIA_GTAP_TR_LINSOLVE == "mumps"`.
  - `test_retakes_the_frozen_3x3_photos` (skip without pymumps, as `tests/family` does): run the regenerator for each `gtap7_3x3` variant into `tmp_path` with `--no-gates`, then for every file in the committed folder (`photos.unpacked`): the same file exists; every `VarCells` value, lb, ub equal within 1e-9 relative (`abs_tol=1e-12`), `fixed` and row flags equal; B's `con_names`, `var_names`, `incidence`, `forced`, `n_deact`, `n_fixed` equal; `settled` values within 1e-9; S `code` and `converged` equal.
- [ ] **Step 2: Run** `PYTHONPATH=src /opt/homebrew/envs/eq-mumps/bin/python -m pytest tests/scripts/test_regen_photos.py -q -p no:cacheprovider`. Expected: FAIL (script missing).
- [ ] **Step 3: Implement** the script and the `photos.py` text.
- [ ] **Step 4: Run** the same command at a clean commit; quote the SHA. Expected: PASS. A difference is a finding: find its cause (the design's open point is the numbering of the settle's photos); do not loosen 1e-9.
- [ ] **Step 5: Commit** `feat(family): regen_photos.py retakes the photos on the core (MAR-218)`.

### Task 5: The prep snapshot for any Pyomo template; GTAP moves onto it

**Files:**
- Create: `src/equilibria/backends/prep_snapshot.py`, `scripts/dev/regen_prep_snapshot.py`
- Modify: `tests/templates/gtap/_period_snapshot.py` (thin shim), `tests/templates/gtap/test_gtap_on_core_snapshot.py`
- Move: `data/gtap7/gtap7_3x3/equilibria_period_snapshot/` → `equilibria_prep_snapshot/` with `period_snapshot.json` → `prep_snapshot.json` (bytes unchanged; `period_snapshot_pre-81bca7e4.json` dropped only if nothing reads it — `git grep` first); `source.yaml` rewritten by `write_source.py --no-run`
- Test: `tests/backends/test_prep_snapshot.py`

**Interfaces:**
- Consumes: Task 1 camera.
- Produces:
  - `class SnapshotCamera(Camera)`: `shots: list[dict]`; on `"solve"` (extra `name`, `params`) records `{"call": f"solve:{name}", "components": component_hashes(pyomo) | {"params": params_hash(params)}}`; on `"prepared"` records `{"call": f"solve:{period}", ...}` only if the run shoots no `"solve"` points; on `"final"` `{"call": "final", "components": component_hashes(pyomo)}`.
  - `component_hashes(m) -> dict[str, str]`, `params_hash(params) -> str` (moved verbatim from `_period_snapshot.py`: `_num`, `_expr`, `_component_hashes`, `_params_hash`).
  - `fake_solver_recipe(recipe: Recipe) -> Recipe`: every `KindPlan.solver` replaced by one returning `"optimal"` and calling `model.record_solve({"termination_code": 1, "residual": 0.0})` when the model has it.
  - `take(template, recipe, *, shock=None, seam: ContextManager | None = None) -> list[dict]`: runs `Exercise(template, fake_solver_recipe(recipe) if seam is None else recipe, shock=shock, camera=cam)` inside `seam`.
  - `diff(expected: list[dict], got: list[dict]) -> list[str]` (moved from the shim).
  - `load(path) -> dict`, `write(path, cases: dict[str, list[dict]])` (sorted keys, indent 1).
  - GTAP seam: `gtap_fake_seam()` in `src/equilibria/templates/gtap/prep_snapshot_seam.py`, a context manager patching `path_gtap._load_path_capi` with today's fake, extended to shoot `"solve"` with `name=closure_config.name`, `params=params`.
  - `regen_prep_snapshot.py --template gtap|simple_open`: writes the template's cases JSON and calls `write_source.py --kind data --no-run`.

- [ ] **Step 1: Write the failing tests**:
  - `test_gtap_cases_equal_the_frozen_snapshot`: for each of the eight `CASES`, `take` with `gtap_fake_seam()` equals the case in `prep_snapshot.json` (`diff(...) == []`).
  - `test_gtap_seam_covers_the_settle`: inside `gtap_fake_seam()`, the case `gtap_f35` runs with `path_capi_python` made unimportable (monkeypatch `sys.modules`) and still returns its three shots.
  - `test_fake_solver_recipe_records_success`: on `simple_open`, every period's code is `"optimal"` and no real solver is called (monkeypatch the template's solve to raise).
- [ ] **Step 2: Run** `uv run pytest tests/backends/test_prep_snapshot.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**; make the shim re-export `take(case, monkeypatch)` (mapping a case to `template, recipe, shock` as today), `_load_params`, `DATASET`, `CASES`, `diff`, `load_fixture`; move the data folder and re-record it.
- [ ] **Step 4: Run** `uv run pytest tests/backends/test_prep_snapshot.py tests/templates/gtap/test_gtap_on_core_snapshot.py tests/templates/gtap/test_altertax_shares_held.py tests/templates/gtap/test_altertax_armington_shares_fixed.py -q` at a clean commit. Expected: PASS, hash for hash.
- [ ] **Step 5: Commit** `feat(backends): a prep snapshot any Pyomo template can keep; GTAP's moves onto it (MAR-218)`.

### Task 6: simple_open's prep snapshot

**Files:**
- Create: `data/stdcge/hosoe_2x2/equilibria_prep_snapshot/{prep_snapshot.json,source.yaml}` (dataset `hosoe_2x2_equilibria_prep_snapshot`), `tests/templates/simple_open/test_prep_snapshot.py`

**Interfaces:**
- Consumes: Task 5 `take`, `fake_solver_recipe`, `diff`, `load`, `regen_prep_snapshot.py`.

- [ ] **Step 1: Write the failing tests**:
  - `test_prep_snapshot_unchanged`: `take(SimpleOpenEconomy(), its default recipe, shock=<the recipe's default shock>)` → `diff(load(...)["default"], got) == []`.
  - `test_a_changed_coefficient_is_named`: the same run with one calibrated coefficient of one block changed by 1e-6 relative (through `SimpleOpenEconomy`'s calibration) → `diff` is non-empty and every line names the call and that coefficient's component.
- [ ] **Step 2: Run** `uv run pytest tests/templates/simple_open/test_prep_snapshot.py -q`. Expected: FAIL (no folder).
- [ ] **Step 3: Record** `uv run python scripts/dev/regen_prep_snapshot.py --template simple_open`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `test(simple_open): a prep snapshot of its preparation (MAR-218)`.

### Task 7: Docs, spec sync, test groups, gates

- [ ] **Step 1:** Add new test files to `.github/test_files_python.txt` by hand; `docs/glossary.md` gets "camera" and "prep snapshot"; `docs/site/guide/architecture.md` a short paragraph on the camera; sync the three ADDED requirements into `specs/solver/specs/specs.md` exactly as the delta states them and update `Last synced:`.
- [ ] **Step 2:** `uv run pytest -m "not gams" -q` and the family tests with the MUMPS env at a clean commit; quote the SHA.
- [ ] **Step 3:** `uv run python scripts/gtap/run_parity_gates.py` (about 20 min); commit any docs it rewrites.
- [ ] **Step 4:** PR body (`mattpocock-skills:pr`) with the SHA, the Task 4 and Task 5 reproduction results, and the note that MAR-326 retakes the 3x3 photos and the GTAP prep snapshot on GTAP 10A. Run `python3 ~/datos_privados/guard/scan_private.py text <body>` and `... push <repo>`. Ask the maintainer for the OK to push and open the PR.

# A camera on the core driver: design

## Context

**What the photos were.** A photo folder (`data/gtap7/<ds>/equilibria_pyomo-photo_<tag>/`)
holds one Pyomo run of a dataset and closure. `family/prep_capture.py` (readers
still alive: `Photo`, `VarCells`, `RowCells`, `load`, `pairs`, `load_a2`,
`final_photo`) defines its records. The writers were deleted in `b3f1dc16`. The
last version with writers and call sites is `fdc69936`, and the regenerator
`scripts/family/regen_photos.py` + `capture_prep.py` last existed at `c04b38a1^`.
The writers were switched on by `EQUILIBRIA_FAMILY_PREP_CAPTURE=<dir>`:

| File | Taken | Where (at `fdc69936`) | Holds |
|---|---|---|---|
| `<n>_a_<period>` | start of a period's preparation | the period preparer's start (`fdc69936`) | every Var cell (value, fixed, lb, ub) of all periods; every row's active flag |
| `<n>_a2_<period>` | end of the preparation | the period preparer's end | same as A |
| `<n>_b_<period>` | after the NLP-square deactivate/fix loop, before PyomoNLP | `solver/path_capi.py:1595` | the period's Var cells, all rows, `con_names`/`var_names` in paired order, `incidence`, `forced` pairs, `n_deact`, `n_fixed` |
| `<n>_p_<period>` | after the Newton writeback | `path_capi.py:2721` | the period's Var cells |
| `<n>_s_<period>.json` | same | same | solve record: code, nit, residual, linsolve, MUMPS ICNTL, null pivots, trace, wall time, closure |
| `final` | end of the run (not `settle_only`) | the old multiperiod driver's last line | all Var cells and row flags |
| `settled` | after `_settled_check_point` | `blocks/gtap/factor.py:552` | `{var: {index: value}}` of the check period |

`n` counts preparations in the process: on `gtap7_3x3`, `001` base and `002` check
are the settle inside `calibrate_base`; `003` base, `004` check and `005` shock are
the main run. Base has only A and A2.

Each folder also has `model_print.json` (`blocks/gtap/fingerprint.model_print`:
data, closure, `pyomo_code`, `shared_code` hashes) and its `source.yaml`.
`family/photos.py` keeps six `VARIANTS` (three for `gtap7_3x3`, one each for
`gtap7_10x7`, `gtap7_15x10` and the 20x41 dataset), checks every output's sha256
and that the linsolve is MUMPS, and `freshness` marks a photo `stale` when a
Pyomo-only file changed. About twenty family test files read them through
`tests/family/_prep.py:capture_dir`. A missing photo fails, it never skips.

**What the period snapshot is.** `tests/templates/gtap/_period_snapshot.py:take`
already runs on the core: it builds `Exercise(GTAP(...), gtap_static(...))` for
each of eight cases, replaces the PATH C API (`path_gtap._load_path_capi`) with a
fake that hashes every Pyomo component (Var cells, Params, Constraint and
Expression text with rounded numbers, model attributes, the solver's `params`)
and returns code 1, then adds a final entry. `period_snapshot.json` stores
`{case: [shots]}`. The JSON's only reader is
`test_gtap_on_core_snapshot::test_exercise_prepares_like_the_driver`; `take`
itself is also used by `test_altertax_shares_held.py` and
`test_altertax_armington_shares_fixed.py`. It was
recorded by the old driver, so today it proves "core prepares like the old
driver".

**The driver today.** `core/driver.py:fly_period` runs `plan.before` steps, the
solve (`plan.strategy(model, plan.solver)`), the residual, then `plan.after`.
`Exercise.run` builds the model and calls `fly`. Every template on the driver
(simple_open, gtap6, MANAGE, horridge_simple, GTAP) reaches its model through
the `PeriodModel` protocol (`core/period_model.py`: `var_names`, `var_cells`,
`values`, `fixed_cells`, `bounds`, `row_names`, `active_rows`, ...). Pyomo models
are `backends/pyomo_periods.PyomoPeriodModel` with the ConcreteModel in `.pyomo`.

## Approach

### 1. The camera interface (`core/camera.py`)

```python
class Camera(Protocol):
    def shoot(self, point: str, model: PeriodModel, period: str | None, **extra: Any) -> None: ...
```

Points named by the driver: `"start"` (before the first `before` step),
`"prepared"` (after the last `before` step, right before the solve), `"solved"`
(after the solve and its residual, before the `after` steps), and `"final"`
(after the last period, `period=None`). Only the outermost run shoots `final`:
`Exercise.run` holds one camera run over the build and the run and shoots
`final` itself, so the settle's `fly` inside the build is nested and does not
(as the old capture skipped `capture_final` when `settle_only`); a `fly` called
on its own shoots `final` when it is the outermost. Points named by a solver: any string, with
its payload in `extra` (GTAP: `"squared"`, `"solve_record"`, `"settled"`).

The active camera lives in a `contextvars.ContextVar`. `Exercise.run` sets it
around the build **and** the run (GTAP's settle runs inside `template.build`:
`gtap_block_model.py:937` → `FactorBlock.calibrate_base` → its own
`fly(..., gtap_static(settle_only=True))` at `factor.py:546`), and resets it after
them, also on an exception. A `fly` given `camera=None` keeps the camera already
active, so a nested run is photographed by the outer camera; a `fly` given a
camera sets it for its own length.
`camera.current()` returns it or `None`. The driver calls the camera directly;
code below the driver (`path_capi.py`, `factor.py`) calls
`camera.current()` and does nothing when it is `None`. So a run without a camera
pays one `None` check per point, and no environment variable is involved.

`fly(model, recipe, *, camera=None, ...)` and `fly_period(..., camera=None)` take
it, and `Exercise(..., camera=None)` passes it on. The driver stays model-free
(ADR-0011): it passes the `PeriodModel` and the point name and knows nothing of
what the camera records.

### 2. The photo camera (`family/photo_camera.py`)

A `Camera` that writes the existing layout, so `prep_capture`'s readers and the
family tests do not change. Photos are Pyomo photos: the photo camera reads the
period model's `.pyomo` directly, walking every `Var` and `Constraint` as the old
writer did (cells with no period index included; a row's flag is
`comp[idx].active and comp.active`), not through the `PeriodModel` interface,
which only yields period-indexed cells. The `Camera` protocol stays
backend-free; a camera may require a backend.

- `start` → `<n>_a_<period>`, `prepared` → `<n>_a2_<period>`, built from the
  `PeriodModel` interface (all periods' Var cells with value, fixed, lb, ub; each
  row's active flag), into the same `Photo`/`VarCells`/`RowCells` records.
- `solved` → `<n>_p_<period>` (the period's Var cells), only when the period was
  solved.
- `squared` (from `path_capi.py`, payload: the paired names, incidence, forced
  pairs, counts) → `<n>_b_<period>`; `solve_record` → `<n>_s_<period>.json`;
  `settled` (from `factor.py`) → `settled`; `final` → `final`.
- `n` counts `start` points in the process, as before. If the core's sequence
  differs from the old one (for example the settle inside `calibrate_base` is no
  longer two preparations), the camera writes what the core does and the readers'
  file names follow it (see the open question).

The hooks in `path_capi.py` and `factor.py` go back where they were at
`fdc69936` (the same payload), now calling `camera.current()`.

### 3. The regenerator (`scripts/family/regen_photos.py`)

Brought back from `c04b38a1^` with the capture swapped for the camera: for each
requested variant of `photos.VARIANTS` it runs the same core exercise the
`pyomo_solve` parity helper runs (`_solve_shock`: `Exercise(GTAP(base_calibrated=True, ...),
gtap_static(base_calibrated=True, solve_check=True))`, MUMPS linsolve) with a
`PhotoCamera` into `<folder>.tmp`, gzips, writes `model_print.json`, writes the
`source.yaml` (ADR-0010), then swaps the folder in. It keeps its `--dataset`,
`--all`, `--root`, `--no-gates` options, the solver settings of the old capture
(the NLP route, `solve_nlp=True`, with `NEWTON_MUMPS` from
`scripts/gtap/perf_budget_*.py` and `EQUILIBRIA_GTAP_TR_LINSOLVE=mumps`, in a child
process; B and S are written in the `[nlp-square]` branch), both disk caches
off (`EQUILIBRIA_GTAP_MODEL_CACHE` unset, `EQUILIBRIA_SEED_CACHE_DISABLE=1`, so
the settle always runs), and the post-run gate (the
`pyomo_solve` parity cases of the regenerated datasets). Large datasets keep the
rules: no Pyomo command naming the largest dataset without the approved
override, and only the 3x3 variants are regenerated in this change.

### 4. The prep snapshot, for every Pyomo template (`backends/prep_snapshot.py`)

The hashing in `_period_snapshot.py` (`_num`, `_expr`, `_component_hashes`,
`_params_hash`) moves to the package as a `SnapshotCamera`. At each `prepared`
point it records `{"call": "solve:<period>", "components": {...}}` from the
period model's `.pyomo`; at `final` it records the final entry.

No solver runs in a snapshot. Each template gives the helper its **fake solve
seam**, a context manager that makes every solve of the run (nested ones
included) return success without touching the model and, where the template's
`after` steps read it, record that success (`model.record_solve`):

- GTAP keeps today's seam: `path_gtap._load_path_capi` patched to a fake
  `_run_path_capi_nonlinear_full`. It reaches the settle inside the build, and
  the fake itself shoots the point `"solve"` with `extra` `name=<closure name>`
  and `params=<staged params>`, so GTAP's shots keep their `solve:<closure>`
  names and their `params` component, taken where they are taken today.
- A template with no seam of its own gets a generic fake strategy that swaps
  `plan.strategy` for one returning success; its shots are taken at
  `prepared`, named `solve:<period>`.

The snapshot camera records at `"solve"` when the run shoots it, else at
`"prepared"`.

- `take(template, recipe, *, shock=None, seam=None) -> list[dict]` runs one case.
  `tests/templates/gtap/_period_snapshot.py` stays as a thin shim with today's
  `take(case, monkeypatch)`, `_load_params` and `DATASET`, because
  `test_altertax_shares_held.py`, `test_altertax_armington_shares_fixed.py` and
  others import them.
- A folder `equilibria_prep_snapshot` holds `prep_snapshot.json`
  (`{case: [shots]}`) and its `source.yaml`. A generic test helper compares a
  run against it and names the changed components per call.
- `regenerate` writes the JSON for a template's cases (a small script under
  `scripts/dev/`), so a template's snapshot can be retaken when its model changes
  on purpose.

GTAP keeps its eight cases. GTAP's solve record name (`solve:<closure name>`)
comes from the GTAP strategy, not the driver: the snapshot camera takes the name
the strategy would report from `extra` when given, and the period name otherwise.
`simple_open` gets a snapshot with its default recipe (base, check, shock).

## Alternatives considered

- **Pyomo live in the 3x3 family tests instead of photos.** Changes about twenty
  test files and leaves the large datasets' photos with no way to retake them.
- **Only the points outside the solver (A, A2, final, settled).** B and P need
  the solver's internals, and several family tests read B.
- **An environment variable switching the capture on (as before).** Hidden
  state, and the camera could not differ per run; an argument plus a context
  variable is explicit and still reaches the solver.
- **Keep the GTAP snapshot as it is and only re-record it.** Works for GTAP only;
  the maintainer asked for one that serves every template.

## Verification

0. **Order of the points.** A unit test with a recording camera on `simple_open`
   checks the sequence `start, prepared, solved` per period then one `final`; one
   on `gtap7_3x3` with `base_calibrated=True` checks that the settle's points come
   first and that `final` appears once.
1. **Camera off changes nothing.** The whole `-m "not gams"` suite and the
   family tests pass unchanged; a test asserts that a run without a camera never
   calls `camera.current()` consumers with a camera set.
2. **The camera reproduces the frozen photos.** On the current `gtap7_3x3` data
   (GTAP 11, still on main), regenerate the three 3x3 photo folders into a
   temporary root and compare with the committed ones: every A, A2, B, P cell and
   `final`/`settled` value within 1e-9 relative, same pairing and counts in B.
   Any difference is explained before going on (ADR-0008).
3. **The snapshot reproduces the frozen one.** The generic `take` for GTAP's
   eight cases equals today's `period_snapshot.json` hash for hash.
4. **simple_open.** Its prep snapshot is recorded; changing one coefficient in
   one of its blocks makes the snapshot test name that component.
5. Gates: `run_parity_gates.py` before the push (the change touches GTAP code).

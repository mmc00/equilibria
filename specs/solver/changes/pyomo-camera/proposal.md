# A camera on the core driver: photos and prep snapshots for every template

## Why

The family (JAX) tests check themselves against saved Pyomo photos
(`data/gtap7/<ds>/equilibria_pyomo-photo_*`), and `test_gtap_on_core_snapshot`
checks the GTAP preparation against a saved snapshot
(`data/gtap7/gtap7_3x3/equilibria_period_snapshot`). Both are frozen: the code
that took them lived in the old GTAP multiperiod driver and in `path_capi.py`, and
it was deleted with that driver (`b3f1dc16`, `c04b38a1`). When a dataset changes,
as `gtap7_3x3` does in MAR-326 (GTAP 11 to GTAP 10A), nothing can take them
again, and the tests that read them fail. The snapshot is also GTAP-only, although
every template now runs on the same driver.

## What changes

- The core driver takes an optional **camera**. When one is given it is called at
  fixed points of every period (start, prepared, solved) and once at the end of
  the run; without one the driver behaves exactly as today.
- The camera reads the model through the `PeriodModel` interface, so it works for
  every template. GTAP's solver-internal points (the squared system, the solve
  record, the settled point) report to the same camera from `path_capi.py` and
  `blocks/gtap/factor.py`.
- `scripts/family/regen_photos.py` comes back, on the core, and writes the photo
  folders in the layout the family tests read today.
- The GTAP period snapshot becomes a **prep snapshot** any Pyomo template can
  have: "the preparation of this template did not change without notice". GTAP
  (the eight current cases) and `simple_open` get one in this change.

## Issues

- Linear MAR-218 (port the photo capture to the core).
- Needed by MAR-326 (gtap7_3x3 on GTAP 10A), which regenerates the 3x3 photos and
  the GTAP prep snapshot after this change merges.

## Impact (areas, ADRs)

- `solver` (`family/photos.py`, `family/prep_capture.py`, `solver/path_capi.py`),
  `blocks` (`core/driver.py`, `core/exercise.py`), `templates/gtap`
  (`blocks/gtap/factor.py`, the snapshot tests), `templates/simple_open` (its
  snapshot test).
- ADR-0011 (one driver fed by a recipe): kept. The driver still knows no model;
  it only passes the camera the period model and the point's name.
- ADR-0010 (sources): every photo and snapshot folder is written with its
  `source.yaml`.

# GTAPCOUR on a database outside data/ design

## Approach

1. **Loader.** `load_gtapcour` takes a name or a folder (`resolve_source`).
2. **Command-file closure.** The closure argument takes a named closure or the
   exogenous cells of a Command file (`cmf.read_cmf_run`, its swaps applied);
   the family build and the Pyomo model fix those cells. The squareness check
   stays.
3. **Shock from a file.** The shared reader parses `shock v(args) = file f
   header "h";`, reads the header with `read_har`, checks that its shape matches
   the shocked cells and stores one value per cell as for a numeric shock.
4. **Harness.** `run_exercise`, `richardson_run` and `compare_run` accept a
   folder, a `CmfRun` and the reference's folder; a case given by folder runs
   and compares as the same case given by name. `compare_run` takes a cell
   exception on a value header (by header and index, a relative bound) and a
   per-header `zero_below` for the Cournot values.

## Verification

Unit tests for the loader, the Command-file closure, the shock from a file and
the swap in either order; `test_case_by_folder_equals_by_name` on the family
backend.

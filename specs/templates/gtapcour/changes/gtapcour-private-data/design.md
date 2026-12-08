# GTAPCOUR on a private GTAP database design

## Context

comex_gtap ran GTAPCOUR (RunGTAP's `gtapcour.exe`) on its own aggregations
with `shared/gempack.py`: RunGTAP's standard gtapcour closure plus four swaps
`qo(f, r) = pfactreal(f, r)` for `UnSkLab` and `SkLab` in `CRI` and the partner
(`TUR` here), the shock `tms = file tmsk.har header "tmsk"`, and Gragg 2-4-6
with `subintervals = 8` and `automatic accuracy = no`. Each case folder holds
`basedata.har`, `default.prm`, `sets.har`, `tmsk.har`, its own `gtapcour.tab`,
the Command file and the `.sl4`, but no `sl4dump.har`. The data is
GTAP-licensed (maintainer, 2026-12-06): private verification only.

Today `load_gtapcour(dataset)` and `load_gtap6(dataset)` find their folder with
`equilibria.sources.dataset_dir`; `gtapcour.cmf.read_run` maps a Command file
to one of the six named closures and raises on any swap, although the shared
reader (`babel/gempack/cmf.py`) already applies swaps. The shared reader reads
only numeric shocks.

## Approach

1. **Private folder layout.** `EQUILIBRIA_COMEX_DATA` points to a root
   (`~/datos_privados/comex_gtap/` on the maintainer's Mac) with one folder per
   case: `<root>/pond_a/` holding the files above, plus `sl4dump.har` of the
   comex run and `fine/sl4dump.har` (and `updated.har`) of the fine run. The
   zip is unzipped there, never inside a repo.
2. **Loader.** `load_gtapcour` and `load_gtap6` take `str | Path`: a name goes
   through `dataset_dir` as today, a `Path` is the folder itself.
3. **Command-file closure.** The closure argument takes a named closure or a
   `CmfRun` (the shared reader's result); `period_model` and the family build
   fix its `exogenous` cells instead of `expected_cells(name)`. The squareness
   check stays. Only `expected_cells` reads the closure name today (the
   blocks, the calibration and `apply_shock` do not), so this is a
   substitution; the unemployment constants `UNEMP_ENDOWMENT` and
   `UNEMP_REGION` stay for the named closures only. `run.shocks` has the
   shape `apply_shock` already takes (`{name: {index: GEMPACK pct}}`).
4. **Shock from a file.** The shared reader parses `shock v(args) = file f
   header "h";`, reads the header with `read_har`, checks that its shape
   matches the shocked cells, and stores one value per cell as for a numeric
   shock. Every Command file that reads today reads the same.
5. **Reference.** comex ran `pond_a`'s Command file twice, at Gragg 2-4-6
   with 8 and with 12 subintervals (maintainer, 2026-12-06); the
   12-subinterval run (`fine/`) is the reference. `sltohta` on the VM
   (`jax-win`, RunGTAP 3.75) dumps both solutions. Output goes only to the
   private folder. The VM cannot make a finer run licence-free (`tur_bal`'s
   failed, 2026-12-07).
6. **Ladder and comparison** (port-to-jax, stretch 2, on the family backend
   only): the base reproduces with zero residuals; the shocked run is walked by
   the parity harness (`parity.richardson_run`, K = 4 first, more if the
   shock is large, as the FTA runs) and compared with `compare_run` against the
   fine run. Then the coarse run against the fine run gives GEMPACK's error.
   A gap above the tolerance is cross-injected both ways (gempack-to-blocks)
   before it is called ours.
   The harness takes a case, not only a dataset name: `run_exercise`,
   `richardson_run` and `compare_run` accept a folder, a `CmfRun` and the
   reference's folder (builder's call: generalise them rather than copy them
   into the test). A private case uses no `CELL_EXCEPTIONS` and no
   `STEPS_FAMILY` entry; the 28x3 runs behave as today. Zero-data cells come
   from `gtap6.parity.dead_cells`, which reads only the data.
7. **Test.** `tests/family/test_gtapcour_private.py`, marked `private` and
   `slow`, skipped without the folder; added to the CI groups but never run
   there.

## Checks before the port

- comex's `gtapcour.tab` must equal the repo's (`cmf.model_folder()`); if it
  differs, stop and bring the difference to the maintainer before any code.
- `default.prm`: ESBT = 0 on the oligopoly goods (the calibration refuses
  otherwise). ESBD may differ from ESBM: the TABLO's E_DELAST reads ESBD only
  and GEMPACK does not check them, so the calibration's guard is dropped and we
  replicate GEMPACK (maintainer, 2026-12-06; tur_bal has ESBD != ESBM). With
  ESBD != ESBM the perceived elasticity is GTAPCOUR's own approximation, not
  ours.
- `OLIG` may be stored with a size-1 second axis (comex: `TRAD_COMM x OLIG`);
  GEMPACK drops it, and so does the loader.
- The Command file has six swaps, not four: also `dtbalr(r) = cgdslack(r)` for
  CRI and the partner; GEMPACK takes a swap in either order.
- `sltohta`'s dump of this case must read with `parity.read_reference` (long
  names and set elements per header), as the 28x3 dumps do.
- The case's sizes (from `sets.har`) decide whether the solve needs MUMPS
  (`eq-mumps` env); no 20x41-class run on the Mac without the maintainer's OK.
- Zero-data patterns the 28x3 base does not have.

## Tolerance

The whole parity rule of `Parity with GEMSIM in every GTAPCOUR run` applies:
percent and Divisia cells within 1e-5 of their level (1e-4 points below
-90 %), updated.har values within 1e-5 relative. No cell exception exists for
a private case; only the maintainer can approve one, after cross-injection
proves the gap is GEMPACK's.

pond_a has one, approved by the maintainer on 2026-12-08 on extrapolation
evidence instead of cross-injection: the Milk route CRI->TUR (qxs and
p_VXMD_L, and the cell of VIWS, VXWD and VXMD). Ours is the same to every
printed digit at 32/64, Hermite 16 and Hermite 8; GEMPACK's 8- and
12-subinterval runs move toward ours, and their order-4 and order-6 limits lie
on either side of it. Its bound is the order-4 limit's distance from the
12-subinterval run: 1.1 points, 2.8e-5 relative on the values. `compare_run`
takes an exception on a value cell for it (header and index, relative bound).

A CVR cell below 1e-4 in the base data is a zero with rounding on it and is
not compared, as a zero-data cell (maintainer, 2026-12-08): pond_a has 20 CVR
cells from 0.01 to 0.64 and 860 of 1e-8 or less (582 negative), none between,
and GEMPACK moves the small ones by up to 6 % (CVR(15,40): 2.5e-14, 2.0e-7 at
8 subintervals, 2.4e-14 at 12). SCAL is compared whole: its small cells (about
1e-7, none negative) pass.

## Alternatives considered

- **A hand-typed seventh closure** ("standard plus four swaps"): faster for
  `tur_bal`, but every case with other swaps would need another. The
  maintainer chose the Command-file closure (2026-12-06).
- **Compare against the coarse 2-4-6 run only** and widen the tolerance where
  GEMPACK is coarse: widens a tolerance without a proven cause (ADR-0008). The
  maintainer approved the fine VM run (2026-12-06).
- **Pyomo**: aggregations of this size are run on JAX only.

## Verification

`tests/family/test_gtapcour_private.py` on the maintainer's Mac with
`EQUILIBRIA_COMEX_DATA` set; without it the test reports a skip. The record of
the run (SHA, time, the largest gap per variable, GEMPACK's coarse-vs-fine
gap) goes in this change as sizes only, never values of the database.

## Decisions (maintainer, 2026-12-06)

- Start with one case, Turkey `pond_a` (first `tur_bal`, 2026-12-07); the
  others only if it closes.
- The data never enters the repo, CI, `data/`, a PR or a spec.
- The closure is read from the Command file (option A).
- comex's 12-subinterval run of `pond_a` is the reference (2026-12-07; a fine
  VM run of `tur_bal` was planned and could not run licence-free).
- ESBD != ESBM is accepted: DELAST from ESBD only, as GEMPACK (option A).

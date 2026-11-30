# A warm AlterTax run on the family route as fast as GEMPACK design

## Context

One warm 20x41 run of `scripts/family/altertax_rungtap_measure.py` (family cache full,
MUMPS, `OMP_NUM_THREADS=1`), about 170 s on a quiet laptop, timed with
`equilibria.family.phases` and wall clocks around the main calls:

| Part | s | GEMPACK |
|---|---|---|
| Python, JAX and equilibria imports | ~16 | loads `gtapv7.exe` |
| Setup: cache keys and loads, `mp_build`, masks, the first `square` of check, system builds | ~40 | "reads, formulas etc: less than one second" |
| `settle_check` and `check`: two Newton solves of the base (2 iterations each) | ~35 | no solve of the base |
| `shock`: one Newton solve (4 iterations) | ~20 | Gragg 8-16-32 steps, 56 LU factorizations |
| Decomposition path: K=2 and K=4, four more Newton solves, headers at each point, Richardson | ~45 | subtotals summed inside the same steps |
| `compare_all` | ~15 | none |

GEMPACK runs with 10 OpenMP threads; the conda `mumps-seq` build is sequential, and 10
threads for MUMPS and MKL did not change the times. McAfee scans every file the runs
write and moves the times of both tools by up to 70 %: comparisons are interleaved.

Tried and dropped: the settle cache (`EQUILIBRIA_FAMILY_SETTLE_CACHE=1` with
`EQUILIBRIA_SEED_CACHE_DISABLE=0`; reading the 64 MB seed costs what the settle solve
costs) and a fixed K=4 path (auto takes the Richardson extrapolation of K=2 and K=4, so
a fixed K=4 gives other numbers).

### The floor is the computation, not the setup

The same AlterTax run three times in one Python process (imports, caches and compiled
programs already in memory from the second run on): the exercise (params, solve and the
decomposition path, `seconds.exercise` of the measure script) took 168.6, 148.5 and
143.6 s, `compare_all` 21.2, 14.9 and 18.4 s. GEMPACK takes about 127 s with everything
included. So items 1 and 4 below help but cannot win alone; the gap is in the
computation itself: two Newton solves of the base, one of the shock, and the path
(four Newton steps plus the headers and changes at each point, which `012b0983` cut
from about 57 to 35 s of Python).

### Where the time goes (profile, 2026-11-29)

The numerical method stays (Newton and the path decomposition with Richardson): the
maintainer ruled out Johansen steps and Gragg extrapolation. A cProfile of one warm run
on the Mac (M3 Pro, MUMPS, `OMP_NUM_THREADS=1`; 75 s unprofiled, 116 s profiled) shows
the gap is still Python that walks cells or trees, plus one repeated solve:

| Hotspot | profiled s | What |
|---|---|---|
| `updated._dense_table`, `_Period.__missing__` | ~17 | headers read cell by cell from the arrays |
| `compare/sources._as_index` (1.8 M calls) | ~8 | `compare_all` builds one index per cell |
| `recorder._collect_leaves` (12.8 M calls) | ~7 | the row trees walked again in every run (`fscale`, `squared_system`) |
| `settle_check` + `check` | ~8 real | two Newton solves that land on the same point (2 iterations each, residual 4.97e-12) |
| MUMPS, `F`, `J`, Newton | ~15 | the computation itself |

The Mac runs the warm exercise about 2.2x faster than the laptop (76 s against
~170 s). Cutting ~25-30 real seconds on the Mac is ~55-65 s on the laptop, which puts
the run, `compare_all` included, under GEMPACK's 127 s.

## Approach

In this order, timing after each step:

1. **Headers and `compare_all` as arrays.** `updated._dense_table` and the
   `_Period.__missing__` reads build whole arrays from `mp` (same codes and order), and
   `compare/sources._add` / `_as_index` index a header in one vectorized pass.
2. **No second solve of the base.** When the recipe has `base_calibrated=True`, the
   family route copies the settled base into the check period instead of solving it
   again, after checking the residual there against the Newton tolerance (refuse, as
   today, when it does not hold).
3. **The row trees' leaves on disk.** The leaf tables `fscale.leaf_table` and the
   squared system read from `recorder.var_leaves`, plus what `_period_system` builds
   and does not depend on the levels (`CellIndex`, `ArrayIncidence`, squared ids), kept
   next to the family records under the same key and code digest.
4. **The shock and the path share points.** The shock is the last point of the K-step
   path (each sub-step a Newton solve from the previous point), so the separate shock
   solve goes.
5. **Timing like for like.** A script that interleaves GEMPACK and equilibria on the
   laptop, at least three rounds, `compare_all` included.

## Alternatives considered

- Johansen steps with Gragg extrapolation, as GEMPACK: ruled out by the maintainer.
- More Python polishing judged by wall clocks alone: the machine's spread (±25 %) hid
  the hotspots; the profile above names them.
- A multithreaded MUMPS: worth a measurement, but threads did not help the BLAS part.

## Verification

- Items 1, 3 and 5: the MAR-246 golden and the family tests unchanged, bit for bit.
- Items 2 and 4: every AlterTax gate against the GEMPACK references of
  `data/gtap7/*/gempack_altertax-*` and `tests/family/test_altertax_*`.
- Time: GEMPACK and equilibria interleaved, at least three rounds, on the laptop.

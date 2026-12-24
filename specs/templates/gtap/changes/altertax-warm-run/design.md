# A faster warm AlterTax run on the family route: design

## Context

A warm 20x41 run of `scripts/family/altertax_rungtap_measure.py` (family cache full,
MUMPS, `OMP_NUM_THREADS=1`) does, in order: the imports; the setup (cache keys and loads,
`mp_build`, masks, system builds); two Newton solves of the base (`settle_check` and
`check`, 2 iterations each); the shock (4 iterations); the decomposition path (K=2 and
K=4, four more Newton solves, headers at each point, Richardson); and `compare_all`.
GEMPACK does not solve the base and sums the subtotals inside its own steps.

Tried and dropped: the settle cache (`EQUILIBRIA_FAMILY_SETTLE_CACHE=1` with
`EQUILIBRIA_SEED_CACHE_DISABLE=0`; reading the seed costs what the settle solve costs)
and a fixed K=4 path (auto takes the Richardson extrapolation of K=2 and K=4, so a fixed
K=4 gives other numbers). More threads for MUMPS and MKL did not help.

### The floor is the computation, not the setup

Running the same AlterTax again in one Python process, with imports, caches and compiled
programs in memory, saves little: the gap is in the computation itself.

### Where the time goes (profile, 2026-11-29)

The numerical method stays (Newton and the path decomposition with Richardson): the
maintainer ruled out Johansen steps and Gragg extrapolation. The hotspots of a cProfile
run, largest first:

| Hotspot | What |
|---|---|
| `updated._dense_table`, `_Period.__missing__` | headers read cell by cell from the arrays |
| MUMPS, `F`, `J`, Newton | the computation itself |
| `compare/sources._as_index` (1.8 M calls) | `compare_all` builds one index per cell |
| `settle_check` + `check` | two Newton solves that land on the same point (residual 4.97e-12) |
| `recorder._collect_leaves` (12.8 M calls) | the row trees walked again in every run (`fscale`, `squared_system`) |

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
5. **Timing like for like.** A script that interleaves GEMPACK and equilibria on one
   machine, at least three rounds, `compare_all` included.

## Alternatives considered

- Johansen steps with Gragg extrapolation, as GEMPACK: ruled out by the maintainer.
- More Python polishing judged by wall clocks alone: the machine's spread hid
  the hotspots; the profile above names them.
- A multithreaded MUMPS: worth a measurement, but threads did not help the BLAS part.

## Verification

- Items 1, 3 and 5: the MAR-246 golden and the family tests unchanged, bit for bit.
- Items 2 and 4: every AlterTax gate against the GEMPACK references of
  `data/gtap7/*/gempack_altertax-*` and `tests/family/test_altertax_*`.
- Time: GEMPACK and equilibria interleaved, at least three rounds, on one machine.

# A warm AlterTax run on the family route as fast as GEMPACK

## Why

On the Windows laptop (i7-1365U), a warm 20x41 AlterTax run on the family route takes
2.77-2.89 min at best (`perf/family-warm-windows`, down from 3.04 on main), while
GEMPACK's `gtapv7.exe` solves the same exercise in 2.12 min when the two run
interleaved on a quiet machine. What remains is Python that walks cells and trees, and a
second solve of the base that GEMPACK does not do (profile in the design).

## What changes

The numerical method stays (Newton, path decomposition with Richardson).

1. **Headers and `compare_all` as arrays.** The AlterTax headers and the comparison's
   indexing built from whole arrays, not cell by cell.
2. **No second solve of the base.** When the settled base is known to replicate the data,
   the check period is that point, not another Newton solve.
3. **The row trees' leaves and the squared system on disk.** Kept next to the family
   records, under the same key, so a warm process loads them instead of building them.
4. **The shock and the path share points.** The shock is the last point of the K-step
   decomposition path, not a separate solve.
5. **Timing like for like.** GEMPACK and equilibria interleaved in one session on the
   laptop, `compare_all` included.

Items 1, 3 and 5 change no number. Items 2 and 4 change what the route computes and keep
every AlterTax gate against the GEMPACK references (ADR-0008).

## Issues

To open, one per item above.

## Impact (areas, ADRs)

`templates/gtap` (the recipe, the AlterTax exercise) and `solver`
(`src/equilibria/family/`, `src/equilibria/backends/`, which has no baseline yet);
`parity` for item 1 (`compare_all`). Relies on ADR-0008 (the reference decides) and
ADR-0011 (one driver fed by a recipe). No new ADR: the numerical method is unchanged.

# Cross-injection and the step emulator

The owner's rule, and step 8: when a cell differs, before any explanation,
(a) put the reference solution into our rows, (b) put our solution into the reference's
equations, (c) solve again from a second start or with a second solver. Explain only with
that evidence. Worked example: `scripts/horridge_simple/tablo_emulator.py`.

## (a) The reference in our rows

Evaluate every levels row at the reference point (`check * (1 + x/100)` from
`sl4dump.har`). List the rows above round-off. One failing row while the next is 1e-6 (SIMPLE:
the `xgdp` row at -0.315, the next at 9.9e-7) names the wrong levels form.

An injection needs every free cell, including the levels-only ones with no TABLO variable
(SIMPLE: `PA = P`, `LAM = 1/AFAC`, the value-added node's quantity and the top's price).
Derive them and list what was not injected, or the table blames rows that only read a stale
cell.

## (b) Ours in the TABLO: a step emulator

Plugging finite changes into the linear equations is not informative (every nonlinear row
has an O(dx^2) residual). Write a literal emulator of the TABLO instead:

1. Type each equation literally as a sparse row in the percent changes, with coefficients
   computed from the current data.
2. Write the run as an ODE in the shock parameter t in [0, 1]. The state is the **log** of
   every level (`(change)` variables: the change). The data follow from the state through
   the Update statements, which are then exact (products of exponentials).
3. Integrate with Gragg's modified midpoint (GEMSIM's own method) and extrapolate in 1/N^2
   from three step counts (4-6-8, confirmed by 8-12-16). Euler with Richardson converges only
   to about 1e-5.
4. Run it from the HAR (as GEMSIM) and from our solved `check` data (as ours). The difference
   between the two starts is the start-point share of the gap.
5. Put our own path into it: K levels solves along the shock (equal-ratio path), each step's
   `100 * d ln` changes into the rows at the step's midpoint data, summed. The relative
   residual must fall 4x when K doubles (the midpoint rule's error). Floor each row's scale
   at 1e-8 of the largest row's: a row that does not move is pure round-off otherwise.
   Rows that read a zero-base cell (no log) and post-solve rows are left out and counted.

```bash
uv run python scripts/horridge_simple/tablo_emulator.py horridge_simple/prod_fixcap --path 16,32
```

SIMPLE small, prod_fixcap: GEMSIM vs emulator 2.3e-6 points, ours vs emulator 1e-7 (the
`xgdp` chain), our path 5.7e-7 at K = 16 and 1.4e-7 at K = 32. Cost: under a second on 5
sectors, about 90 s and 1.6 GB per Gragg triple on 100 sectors (ask before running large).

**The emulator is right only when it reproduces GEMSIM to GEMSIM's accuracy.** When GEMSIM
and ours disagree with the emulator the same way (SIMPLE: `wgdpexp` off 0.023 points on both),
the emulator is wrong (there: one row reused the previous row's vector).

## (c) A second start or solver

Solve from a start jittered by 5 to 30 % and, if available, with a second solver (scipy and
IPOPT). The same point to 1e-13 means the levels solution is unique; an "infeasible" from a
far start is a far start, not a second root.

Two different points that both "solve" are not two roots until, at each one, price x quantity
equals the sum of the parts in every price nest and the residuals hold relative to each row's
own terms. A CES price row with a large elasticity is about 1e-12 on both sides and accepts a
wrong price (MAR-371: gas, sigma 34.4).

## Reading the result

| Result | Owner of the gap |
|---|---|
| (a) fails on one row, (b) and GEMSIM agree | our levels form for that row |
| (a) at round-off, emulator from HAR = GEMSIM, ours = emulator from check | the start point (raw float32 data vs our check), not the port |
| ours = emulator to 1e-9, GEMSIM off the emulator by about its own accuracy | GEMSIM's accuracy: the owner may set the tolerance with this evidence written next to it |
| the emulator disagrees with both, the same way | the emulator |

SIMPLE's three `updated.har` value gaps (1.03e-6 to 1.14e-6) were GEMSIM's: the emulator
put GEMSIM 1.05e-6 off the exact TABLO and ours within 6.8e-8. The owner then set the values
tolerance at 2e-6 with that evidence (`parity.TOL_VALUES`); not an xfail, not a silent change.

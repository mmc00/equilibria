# PATH sees a wrong value of a tiny variable

## Why

On the GTAP 10A 20x41 with tariffs up 10 %, Pyomo with PATH said "optimal" at a wrong
point: 603 of 33,620 trade cells more than 0.1 pp off JAX, which matches GAMS there. The
errors are in Switzerland, the only region with SUBPAR at GEMPACK's floor of 1e-6, in 8 of
20 goods. Its CDE share factors (`zcons`) are about 1e-10, so both sides of their equations
are below PATH's tolerance of 1e-8 and any value passes. The GAMS reference of the 20x41
already scales `zcons` and its equation by their level for this reason.

The model scaling did not help, it made it worse: PATH solved `y = c * x` with `c` the
inverse of the largest entry of the column, where `c` must be that entry.

## What changes

- The column factor is the largest Jacobian entry of the variable.
- `zcons` below 1e-6 is measured in units of its own level, and the rows it enters are
  divided by their largest entry in those units, with no cap. It is what the GAMS reference
  does with `zcons.scale` and `zconseq.scale`.
- No equation and no tolerance changes, and the JAX backend is not touched.

Measured on the 3x3 and the 5x5, with half the goods of one region at a SUBPAR of 1e-6 to
1e-9 (three regions each, 24 cases), against JAX at 1e-6: 24 of 24 solve and agree within
1e-7, where the old scaling got 4 within 1e-4. On the 3x3, 5x5, 9x10, 10x7 and `nus333` as
they are, Pyomo and JAX agree within 1e-10, in about the same time.

On the GTAP 10A 20x41 itself (1695a669, tariffs up 10 % in one go, residual region ROW, a
12-core Linux VM) Pyomo solves in 14.8 minutes, residual 1.2e-11, Walras -4.8e-10. Of
1,988,467 cells of the shock, none is more than 2e-5 off JAX, relative to its level (1e-6
at least). Trade flows above 1,000 dollars are within 0.0022 pp of JAX; the 32 of 33,620
that are more than 0.1 pp off are filler flows of 7 dollars or less.

Scaling every tiny variable, not only `zcons`, was tried and dropped: the filler trade flows
(2e-11) lost digits, two `nus333` shocks ended with PATH code 2 at a tolerance of 1e-9, and
at 1e-8 cells of 5e-7 were off by up to 6e-4 of their size.

## Impact (areas, ADRs)

`solver`. No ADR.

# GTAP7 vs GEMPACK — linearization study

This page measures how close equilibria's levels solution of GTAP7 lands to
GEMPACK's Gragg-linearized one at a +10% global bilateral tariff, across all five
matrix datasets, and how that match moves as (1) the shock shrinks and (2)
GEMPACK's Gragg method is refined.

At the 10% shock the match is **99-100% within 1pp** on every dataset. An earlier
version of this page reported 52-76% and read the gap as linearization: it compared
a capFix Python run (returns not equalized) with the capFlex GEMPACK fixtures. With
the fixtures' closure (`FIXTURE_CLOSURE`, the paper's comparator `_solve_shock`) the
gap is gone (MAR-223).

**Reference number (PR #40):** on Horridge's small SIMPLE shock, GAMS(levels) ≡
GEMPACK(linearized) at 100% within 1pp. This study extends that to the real GTAP7
matrix.

## Scope

Datasets: `gtap7_3x3`, `gtap7_3x4`, `gtap7_5x5`, `gtap7_10x7`, `gtap7_15x10`.
(nus333 / 9x10 remain out of the matrix scope.) Metric: fraction of mapped quantity
cells within **1 percentage point** (absolute pp on %-changes — GEMPACK output is
%-change, so the comparison is |Δ(%change)| ≤ 1pp, not a relative tol).

Cells read **—** where the Windows-produced GEMPACK fixture is not yet present,
and **n/m** where the fixture is there but the row is not measured:
`gtap7_15x10`: a Pyomo solve of it is past the 3-minute cap (ADR-0014). The datasets are the GTAP 10A aggregations (MAR-326).

## Evidence 1 — shock-size sweep (default Gragg steps)

A uniform `tm` shock at decreasing magnitude. GEMPACK is recorded at every size
(`Shock tm = uniform <size>`) and Python is solved at the same size
(`{"imptx": uniform(<size>)}`; 10% is the default tariff, the gate's run).

Each cell reads **within 1pp / within the scaled band**. The scaled band is 1pp at
10% and shrinks with the shock (0.3pp at 3%, 0.01pp at 0.1%): at a small shock
almost no cell moves 1pp, so the fixed band alone would read ~100% whatever Python
does. The **non-linearity** column is |scaled match(10%) − scaled match(0.1%)|.

| dataset | 10% | 3% | 1% | 0.3% | 0.1% | non-linearity |
|---|---|---|---|---|---|---|
| `gtap7_3x3` | 99% / 99% | 100% / 99% | 100% / 99% | 100% / 99% | 100% / 99% | 0pp |
| `gtap7_3x4` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 0pp |
| `gtap7_5x5` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 0pp |
| `gtap7_10x7` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 0pp |
| `gtap7_15x10` | n/m | n/m | n/m | n/m | n/m | — |

## Evidence 2 — Gragg refinement (fixed 10% shock)

Solving the SAME 10% shock with a finer Gragg subinterval count. The match does
not move from 4 to 64 steps: at this shock GEMPACK's linearization error is well
under the 1pp band, so what remains (one 3x3 cell) is not GEMPACK's method.

| dataset | Steps 4 | Steps 8 | Steps 16 | Steps 32 | Steps 64 |
|---|---|---|---|---|---|
| `gtap7_3x3` | 99% / 99% | 99% / 99% | 99% / 99% | 99% / 99% | 99% / 99% |
| `gtap7_3x4` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| `gtap7_5x5` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| `gtap7_10x7` | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| `gtap7_15x10` | n/m | n/m | n/m | n/m | n/m |

## Variables compared

The quantity map (`Q_TO_VAR` in `gempack_reference.py`) — GEMPACK quantity → Python
Var, verified empirically and by economic meaning:

| GEMPACK | Python Var |
|---|---|
| `qfd` | `xda` |
| `qfm` | `xma` |
| `qfa` | `xaa` |
| `qxs` | `xw` |
| `qxw` | `xet` |
| `qms` | `xmt` |
| `qds` | `xd` |
| `qpa` | `xc` |
| `qga` | `xg` |
| `qc` | `xs` |
| `qe` | `xft` |
| `qtm` | `xtmg` |
| `qinv` | `xiagg` |
| `qva` | `xp` |
| `qgdp` | `rgdpmp` |

## Welfare (diagnostic only)

Welfare EV is read from GEMPACK's `decomp.har` (WELVIEW) via `gempack_welfare_ev`
and compared to Python's EV by the 3-branch decomposition (allocative /
terms-of-trade / investment-savings). It is **not** floor-gated: raw welfare `u` is
a sign-flipping second-order quantity where even GAMS and GEMPACK disagree — see
`docs/archive/findings/gempack_welfare_not_cellwise_2026-07-23.md`. This section reports the
EV$ decomposition side by side where a `decomp.har` fixture is present, purely as a
diagnostic.

## ifSUB is faithful

Python's ifSUB condensation reproduces GAMS to the bit (mac gate #1,
`verify_ifsub_equivalence.py`; primary quantity block 99.3–99.9% consistent across
modes on 16,424 cells). See
`docs/archive/findings/gtap_ifsub_is_faithful_not_inverted_2026-07-24.md`.

## Provenance

- van der Mensbrugghe, *The Standard GTAP Model in GAMS, Version 7* (Table D.1:
  `ifSUB` = model condensation, not economics; GEMPACK is a Johansen percent-change
  solver, condensed by nature).
- Horridge, *tpmh0103* SIMPLE model (the GAMS-vs-GEMPACK reference, PR #40).

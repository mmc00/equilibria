# Benchmarks

Variable-by-variable parity between the Python `equilibria` GTAP
Standard 7 implementation and reference GAMS runs, plus wall-time benchmarks
when GAMS can run locally. Numbers come from CSVs committed under
`docs/site/_data/benchmarks/` — Read the Docs renders this page from those
files (it has no GAMS/PATH installed). Regenerate locally with:

```bash
make benchmarks           # all datasets (parity + MCP wall-time)
make benchmarks-nus333    # NUS333 only (also produces local parity + timing)
```

The default number of timing runs is `BENCH_RUNS=5` (override on the
make command line).

Each parity row reports, for one (dataset, phase, variable) triple, how
many cells of the block model match GAMS within `tol_rel=1e-3 / tol_abs=1e-6`
and the worst absolute / relative error observed. The `__SUMMARY__` rows
in the underlying CSV hold per-phase totals.

GAMS also stores its exogenous inputs and some reports as variables; the
block model holds them as data, so they are not in the counts. The five
cells of NUS333 that differ (`psave`, `chiSave` and `us` in the shock) are
the price of savings, where equilibria follows GTAP v7 and not GAMS.

> **Hardware sensitivity:** wall-time numbers depend on CPU, memory and
> filesystem. Parity (cell-level matching vs GAMS) is *deterministic*
> and identical across platforms, but solve times vary. Each section
> below is labelled with the host that produced it. Only compare *ratios*
> (Python vs GAMS-local) across machines.

## Coverage matrix

The authoritative parity-coverage matrix (dataset × kind × ifSUB × phase,
with per-row gap thresholds and CI status) is generated from
`scripts/gtap/coverage_matrix.py`: see
[GTAP 7 Parity Coverage Matrix](gtap7_coverage_matrix.md).


## GTAP Standard 7 — 9 sectors × 10 regions

Reference: `data/gtap7/9x10/gams_mcp_gtap_ifsub1_fbep-zero/out.gdx` (power-scaled 10% imptx shock, `if_sub=False`, `rorflex=10`).

*Generated `2026-12-30T05:55:23Z` from commit `e47e1e8d`.*

### Parity vs GAMS NEOS reference

```{raw} html
<div class="mx-card"><div class="mx-scroll"><table class="mx-table"><thead><tr><th class="mx-lbl">Phase</th><th>Vars matched</th><th>Cells</th><th>Match</th><th>Diverge</th><th>Missing</th><th>Match rate</th><th>Residual</th><th>Run time</th></tr></thead><tbody><tr><td class="mx-lbl"><span class="mx-ds">base</span></td><td>93/93</td><td>45837</td><td>45837</td><td>0</td><td>0</td><td><div class="mx-cell"><span class="mx-num mx-good">100.00%</span><span class="mx-chip mx-good">✓ match</span></div></td><td><span class="mx-ref">not solved</span></td><td><span class="mx-ref">11.01s</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">shock</span></td><td>93/93</td><td>45857</td><td>45857</td><td>0</td><td>0</td><td><div class="mx-cell"><span class="mx-num mx-good">100.00%</span><span class="mx-chip mx-good">✓ match</span></div></td><td><span class="mx-ref">6.35e-09</span></td><td><span class="mx-ref">11.01s</span></td></tr></tbody></table></div></div>
```

> ℹ️ **GAMS-local parity not available for 9x10.** The model has ~10k equations and exceeds the GAMS community-license limit of 2500 rows/cols for nonlinear models. Only the NEOS reference run is used for 9x10.

## GTAP Standard 7 — NUS333 (3 sectors × 3 regions × 3 factors)

Reference: `data/gtap7/nus333/gams_mcp_gtap_ifsub0_fbep-zero/out.gdx` (GAMS 53.5 local, power-scaled 10% imptx shock, residual region `ROW`).

*Generated `2026-12-30T05:55:36Z` from commit `e47e1e8d`.*

### Parity vs GAMS NEOS reference

```{raw} html
<div class="mx-card"><div class="mx-scroll"><table class="mx-table"><thead><tr><th class="mx-lbl">Phase</th><th>Vars matched</th><th>Cells</th><th>Match</th><th>Diverge</th><th>Missing</th><th>Match rate</th><th>Residual</th><th>Run time</th></tr></thead><tbody><tr><td class="mx-lbl"><span class="mx-ds">base</span></td><td>93/93</td><td>854</td><td>854</td><td>0</td><td>0</td><td><div class="mx-cell"><span class="mx-num mx-good">100.00%</span><span class="mx-chip mx-good">✓ match</span></div></td><td><span class="mx-ref">not solved</span></td><td><span class="mx-ref">0.43s</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">shock</span></td><td>90/93</td><td>860</td><td>855</td><td>5</td><td>0</td><td><div class="mx-cell"><span class="mx-num mx-good">99.42%</span><span class="mx-chip mx-warn">5 diverge</span></div></td><td><span class="mx-ref">4.25e-14</span></td><td><span class="mx-ref">0.43s</span></td></tr></tbody></table></div></div>
```

#### Top diverging variables — `shock`

```{raw} html
<div class="mx-card"><div class="mx-scroll"><table class="mx-table"><thead><tr><th class="mx-lbl">Var · py var</th><th>Cells</th><th>Diverge</th><th>Max abs err</th><th>Max rel err</th></tr></thead><tbody><tr><td class="mx-lbl"><span class="mx-ds">psave</span><span class="mx-sub">psave</span></td><td>2</td><td>2</td><td><span class="mx-ref">1.368002e-03</span></td><td><span class="mx-ref">1.300095e-03</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">chiSave</span><span class="mx-sub">chiSave</span></td><td>1</td><td>1</td><td><span class="mx-ref">1.301740e-03</span></td><td><span class="mx-ref">1.300051e-03</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">us</span><span class="mx-sub">us</span></td><td>2</td><td>2</td><td><span class="mx-ref">1.289789e-03</span></td><td><span class="mx-ref">1.298424e-03</span></td></tr></tbody></table></div></div>
```

### Parity vs GAMS local

```{raw} html
<div class="mx-card"><div class="mx-scroll"><table class="mx-table"><thead><tr><th class="mx-lbl">Phase</th><th>Vars matched</th><th>Cells</th><th>Match</th><th>Diverge</th><th>Missing</th><th>Match rate</th><th>Residual</th><th>Run time</th></tr></thead><tbody><tr><td class="mx-lbl"><span class="mx-ds">base</span></td><td>93/93</td><td>854</td><td>854</td><td>0</td><td>0</td><td><div class="mx-cell"><span class="mx-num mx-good">100.00%</span><span class="mx-chip mx-good">✓ match</span></div></td><td><span class="mx-ref">not solved</span></td><td><span class="mx-ref">0.43s</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">shock</span></td><td>90/93</td><td>860</td><td>855</td><td>5</td><td>0</td><td><div class="mx-cell"><span class="mx-num mx-good">99.42%</span><span class="mx-chip mx-warn">5 diverge</span></div></td><td><span class="mx-ref">4.25e-14</span></td><td><span class="mx-ref">0.43s</span></td></tr></tbody></table></div></div>
```

#### Top diverging variables — `shock`

```{raw} html
<div class="mx-card"><div class="mx-scroll"><table class="mx-table"><thead><tr><th class="mx-lbl">Var · py var</th><th>Cells</th><th>Diverge</th><th>Max abs err</th><th>Max rel err</th></tr></thead><tbody><tr><td class="mx-lbl"><span class="mx-ds">psave</span><span class="mx-sub">psave</span></td><td>2</td><td>2</td><td><span class="mx-ref">1.368002e-03</span></td><td><span class="mx-ref">1.300095e-03</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">chiSave</span><span class="mx-sub">chiSave</span></td><td>1</td><td>1</td><td><span class="mx-ref">1.301740e-03</span></td><td><span class="mx-ref">1.300051e-03</span></td></tr><tr><td class="mx-lbl"><span class="mx-ds">us</span><span class="mx-sub">us</span></td><td>2</td><td>2</td><td><span class="mx-ref">1.289789e-03</span></td><td><span class="mx-ref">1.298424e-03</span></td></tr></tbody></table></div></div>
```

### Wall-time benchmark

Median / min / max / mean across the runs in `nus333_timing.csv`. The warm-up run is discarded — both sides solve from cold state then are re-run N times. Lower is better.

```{raw} html
<div class="mx-card"><div class="mx-scroll"><table class="mx-table"><thead><tr><th class="mx-lbl">Solver</th><th>N</th><th>Median</th><th>Min</th><th>Max</th><th>Mean</th></tr></thead><tbody><tr><td class="mx-lbl"><span class="mx-ds">Python equilibria</span><span class="mx-sub">PATH C API, nonlinear full</span></td><td>5</td><td>0.433s</td><td>0.427s</td><td>0.519s</td><td>0.462s</td></tr><tr><td class="mx-lbl"><span class="mx-ds">GAMS local</span><span class="mx-sub">comp_nus333.gms, PATH via GAMS 53</span></td><td>5</td><td>0.699s</td><td>0.683s</td><td>0.729s</td><td>0.704s</td></tr></tbody></table></div></div>
```

```{raw} html
<div class="mx-note"><span>⤷</span><span>Median ratio Python / GAMS-local: <b>0.619×</b></span></div>
```


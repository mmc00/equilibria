# Deltas: stable names

## MODIFIED Requirements

### Requirement: GTAPCOUR from blocks in levels
Source: change gtapcour-levels-template, ADR-0001, ADR-0004, ADR-0011

`GTAPCOUR(dataset="gtapcour_28x3", closure=...)` must build RunGTAP's GTAPCOUR
(`gtapcour.tab`) in levels from gtap6's blocks on Pyomo, with every base market
price equal to 1, the supply price of each oligopoly cell replaced by
`@overwrite` (`PS AC_MARKUP = TO PM`), and Morocco's oligopoly output tax
calibrated as `TO0 = AC_MARKUP0 VOA/VOM`, every GTAPCOUR row exact at the
base point (only gtap6's rows carry the HAR's float32 noise); its recipe must
run `base` (calibrate), `check` (replicate) and the shock in `step` periods.

### Requirement: GTAPCOUR on the family backend
Source: change gtapcour-jax, change gtapcour-hermite-path, ADR-0011, ADR-0014

`GTAPCOUR(backend="family")` must run every recipe of the template with no
Pyomo model, with the same fixed cells and active rows as the Pyomo
single-period model, and must match the Pyomo route within 1e-9 of
`|JAX - Pyomo| / max(|Pyomo|, 1)` in every cell of every period. Every
recorded run of `gtapcour_28x3` must pass the parity tolerance on the family
backend with no cell exception, walked as a Hermite path of 8 nodes.
Pyomo must stay the default backend.

## ADDED Requirements

### Requirement: The named closures solve a unit elasticity exactly
Source: change exact-unit-elasticity, MAR-367

`GTAPClosureConfig.gtap_default()`, `unemp()` and the `gtap7_gempack` closure must solve a
CES nest whose elasticity is exactly 1 as Cobb-Douglas, as GEMPACK does. The field default
of `GTAPClosureConfig()` must stay `unit_sigma="gams"`, which solves it at 1.01 as the GAMS
model of 2018.

- WHEN a named closure is given `unit_sigma="gams"` THEN it solves those nests at 1.01.

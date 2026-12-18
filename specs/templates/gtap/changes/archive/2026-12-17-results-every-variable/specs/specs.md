# Deltas: results-every-variable

## ADDED Requirements

### Requirement: results() reports every % variable of GTAP v7
Source: change results-every-variable, MAR-345

`equilibria.gtap.results()` must give a table for every % variable of `gtapv7.tab`
(RunGTAP 3.75) that a GEMSIM run moves, except those `gtap7_report.excluded()` names
with a reason (policy instruments and the terms-of-trade decomposition). Cells whose
level before the shock is 0 must be listed in `GTAPResults.undefined`. On the recorded
GEMSIM runs of `nus333` the tables must match GEMSIM within 0.05 pp, or within the
bound `tests/gtap/test_results_every_variable.py` names for the variable.

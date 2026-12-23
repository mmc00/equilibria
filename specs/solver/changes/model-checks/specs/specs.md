## ADDED Requirements

### Requirement: The GTAP v7 model can be checked on any dataset
Source: MAR-295, MAR-297

`equilibria.doctor.check_gtap(data)` must return one check each for calibration,
solution, Walras and homogeneity, and `equilibria doctor --gtap DATA` must print them
and exit with 1 when one fails. Homogeneity must compare each variable with the class
(nominal or real) written in the module, never with one read off the run.

- WHEN one flow of the dataset is 1 % off THEN calibration fails and names the
  equation, even if the solver finds an equilibrium.
- WHEN the numeraire rises 10 % and foreign saving is held in dollars THEN homogeneity
  fails and names a variable.

## ADDED Requirements

### Requirement: A model can be checked on any dataset
Source: MAR-295, MAR-297

`equilibria.doctor.check_model(model, data)` must return one check each for calibration,
solution, Walras and homogeneity, and `equilibria doctor MODEL [DATA]` must print them
and exit with 1 when one fails. Homogeneity must compare each variable with the class
(nominal or real) written in the module, never with one read off the run.

- WHEN one flow of the dataset is 1 % off THEN calibration fails and names the
  equation, even if the solver finds an equilibrium.
- WHEN the numeraire rises 10 % and foreign saving is held in dollars THEN homogeneity
  fails and names a variable.
- WHEN a model is dynamic (MANAGE) THEN calibration and homogeneity are reported as not
  measured, with the reason, never as passed.
- WHEN a model gets a public door THEN `check_model` must know it.

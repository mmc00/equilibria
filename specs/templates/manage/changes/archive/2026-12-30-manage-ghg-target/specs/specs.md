# Delta: templates/manage

## ADDED Requirements

### Requirement: An emission target finds its tax
Source: MAR-269, change manage-ghg-target, `data/manage/gams/inc/shockFiles/redGhg.inc`, `inc/model.inc`

The closure `ghg_target(cut)` is the simulation closure with `emiGHG("GHGs")` fixed on upstream's
path (year number `n` of the run at `1 - cut * n / (years - 2)` of the baseline's level) and the
shifter `tEmiD0` of the emission tax free. `shocks.target_exercise(cut, last)` runs it.

- WHEN the cut is 0.10 THEN every cell of every year matches GAMS's run `ghg_target_10` in
  `data/manage/gha_gtap9_policy_years` at the tolerance of the one-year run, on Pyomo and on JAX,
  except `interest` in 2017, loose in GAMS's own row.
- WHEN the closure is compared with GAMS's THEN the same cells are held in every year.
- WHEN there is no target THEN the model has none of the tax's rows and variables of its own.
- WHEN the cut is not between 0 and 1, would take emissions to 0, the data have one solved year, or
  the emission rows are left out THEN it is an error.

### Requirement: Whole Newton steps are checked before they are kept
Source: MAR-269, change manage-ghg-target

On JAX a year is tried with whole Newton steps first. The point is kept only if it converged and no
quantity or price changed sign from last year.

- WHEN it is not kept THEN the trust region starts from the same start, as if nothing had run.

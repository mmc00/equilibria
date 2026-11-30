# MANAGE door (`equilibria.manage`)

The public way in to MANAGE-WB (Ghana, one year): everything to load the run's
data, build, shock and read an exercise. It only gathers the existing pieces
(ADR-0012), so every name below is the same object as in its own module
(`equilibria.templates.manage`), except `load`, `results` and `ClosureConfig`,
which are new.

```python
from equilibria.manage import Exercise, ManageTemplate, manage_one_year, results

ex = Exercise(ManageTemplate(), manage_one_year())
ex.run()          # 2014 calibrated, 2015 solved, on Pyomo + IPOPT
results(ex)       # solver code and residual by year; .tables["pcons"] and the rest
```

A shock of `data/manage/gha_gtap9_shocks` is one call:

```python
from equilibria.manage import shock_exercise

ex = shock_exercise("vat_up")
ex.run()
```

`ClosureConfig` only names the closure: MANAGE's closure is GAMS's own, held in the
template's free masks and the shock's hold cells, and no code reads this class. It
is here because the door contract asks every door for one.

```{eval-rst}
.. automodule:: equilibria.manage
   :members: load, results, ManageResults, ClosureConfig
```

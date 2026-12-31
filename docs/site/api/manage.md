# MANAGE-WB door (`equilibria.manage`)

The public way in to MANAGE-WB (the World Bank's model, Ghana on GTAP 9): load
the base (or make the one of another country, `build_country`), put your own path of GDP and population, write a shock, hold the cells it fixes, run one year or every year to 2030,
read the results, compare a policy with the baseline, and replicate a recorded GAMS run. It only gathers the
existing pieces (ADR-0012), so every name below is the same object as in its own
module, except `results`, `MANAGEResults`, `shock`, `replicate`,
`MANAGEReplication`, `check_steps` and `experiments`, which are new.

<!-- fragmento -->
```python
from equilibria.manage import (
    Change, ClosureConfig, Exercise, MANAGE, Shock, cells_over, load,
    manage_shock_year, results, shock,
)

data = load("gha_gtap9")
cut = Shock("tariff_cut", (Change("tImp", cells_over("iImp"), scale=0.8),), steps=3)
closure = ClosureConfig.baseline().holding(cut, data)
ex = Exercise(
    MANAGE(dataset=data, closure=closure),
    manage_shock_year(steps=cut.steps),
    shock=shock(cut, data, closure),
)
ex.run()
results(ex)
```

The guide: {doc}`../guide/manage_quickstart`; the evidence:
{doc}`../guide/manage_parity_matrix`.

```{eval-rst}
.. automodule:: equilibria.manage
   :exclude-members: Exercise

.. autoclass:: equilibria.templates.manage.closure.MANAGEClosureConfig
   :members: baseline, simulation, ghg_target, holding
```

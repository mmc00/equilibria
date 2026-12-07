# GTAP 6.2 door (`equilibria.gtap6`)

The public way in to Purdue's GTAP 6.2: load a base, pick a closure, shock it,
read the results as GEMSIM reports them, and replicate a recorded GEMSIM run.
It only gathers the existing pieces (ADR-0012), so every name below is the same
object as in its own module, except `results`, `shock` and `replicate`, which
are new.

<!-- fragmento -->
```python
from equilibria.gtap6 import ClosureConfig, Exercise, Gtap6, gtap6_path, load, results, shock

data, closure = load("gtap6_3x3"), ClosureConfig.std()
ex = Exercise(
    Gtap6(dataset=data, closure=closure),
    gtap6_path(),
    shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, closure.closure),
)
ex.run()
results(ex)
```

The guide: {doc}`../guide/gtap6_quickstart`; the evidence:
{doc}`../guide/gtap6_parity_matrix`.

```{eval-rst}
.. automodule:: equilibria.gtap6

.. autoclass:: equilibria.templates.gtap6.closure.Gtap6ClosureConfig
   :members: std, unemp

.. autofunction:: equilibria.gtap6.load

.. autofunction:: equilibria.gtap6.results

.. autoclass:: equilibria.gtap6.Gtap6Results

.. autofunction:: equilibria.gtap6.shock

.. autofunction:: equilibria.gtap6.replicate

.. autofunction:: equilibria.gtap6.experiments
```

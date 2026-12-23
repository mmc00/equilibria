# GTAPCOUR door (`equilibria.gtapcour`)

The public way in to RunGTAP's GTAPCOUR (GTAP 6.1 with a Cournot oligopoly):
load a base, pick one of the six closures, shock it, read the results as
GEMPACK reports them, and replicate a recorded GEMPACK run. It only gathers the
existing pieces (ADR-0012), so every name below is the same object as in its
own module, except `results`, `GtapcourResults`, `shock` and `replicate`, which
are new.

<!-- fragmento -->
```python
from equilibria.gtapcour import ClosureConfig, Exercise, Gtapcour, gtapcour_path, load, results, shock

data, closure = load("gtapcour_28x3"), ClosureConfig.enfenr()
ex = Exercise(
    Gtapcour(dataset=data, closure=closure),
    gtapcour_path(),
    shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, closure),
)
ex.run()
results(ex)
```

The guide: {doc}`../guide/gtapcour_quickstart`; the evidence:
{doc}`../guide/gtapcour_parity_matrix`.

```{eval-rst}
.. automodule:: equilibria.gtapcour
   :exclude-members: Exercise

.. autoclass:: equilibria.templates.gtapcour.closure.GtapcourClosureConfig
   :members: enfenr, enfetr, enuntr, nefenr, nefetr, neuntr
```

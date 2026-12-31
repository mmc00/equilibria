# Names that do not change

From version 1.0.0 on, the names on this page stay: code that uses them keeps working in
every 1.x version. A name leaves, or takes other arguments, only in 2.0.0, and a warning
says so before.

Everything else can change in any version, and the [changelog](../changelog.md) says when it
does. That includes `equilibria.templates`, `equilibria.blocks`, `equilibria.core`,
`equilibria.family`, `equilibria.solver`, `equilibria.simulations`, and every module that is
not named here.

The promise is about names and arguments. A number can change when an error is fixed, because
the reference models decide what is right. The changelog names those changes too.

## Models

Each model has one module, with the same steps in all of them: `load` the data, choose a
`ClosureConfig`, run an `Exercise`, and read its `results`.

### GTAP 7

```python
from equilibria.gtap import (
    ClosureConfig,
    Exercise,
    experiments,
    GTAP,
    gtap_static,
    GTAPReplication,
    GTAPResults,
    load,
    overwrite,
    rate_cut,
    regional_ev,
    replicate,
    results,
    shock,
    summary,
    welfare_decomposition,
    WelfareDecomposition,
    WelfarePath,
)
```

### GTAP 6.2

```python
from equilibria.gtap6 import (
    ClosureConfig,
    Exercise,
    experiments,
    GTAP6,
    gtap6_path,
    GTAP6Results,
    load,
    replicate,
    results,
    shock,
)
```

### GTAPCOUR

```python
from equilibria.gtapcour import (
    ClosureConfig,
    Exercise,
    experiments,
    GTAPCOUR,
    gtapcour_path,
    GTAPCOURResults,
    load,
    replicate,
    results,
    shock,
)
```

### MANAGE-WB

```python
from equilibria.manage import (
    build_country,
    cell,
    cells_over,
    Change,
    check_steps,
    ClosureConfig,
    Exercise,
    experiments,
    load,
    MANAGE,
    manage_one_year,
    manage_shock_year,
    manage_years,
    MANAGEReplication,
    MANAGEResults,
    policy_exercise,
    project,
    replicate,
    results,
    Shock,
    shock,
    SHOCKS,
    target_exercise,
)
```

PEP, simple_open and SIMPLE have no module of their own yet. They work, and they are imported
from `equilibria.templates`, so their names can still change.

## Social accounting matrices

```python
from equilibria.sam_tools import (
    SAM,
    parse_sam,
    export_sam,
    audit_sam,
    mip_to_sam,
    ieem_to_pep,
    sam_from_gtap,
    GTAPDatabase,
)
```

The methods that balance a SAM or a MIP are used as `GRAS().balance(table)`:

```python
from equilibria.sam_tools import (
    RAS,
    GRAS,
    SignedRAS,
    FilledRAS,
    IPFP,
)
```

## Data

```python
from equilibria import (
    dataset_path,
    list_bundled,
    load_bundled,
)
```

```python
from equilibria.babel import (
    read_gdx,
)
```

## Comparing two solutions

```python
from equilibria.compare import (
    Cell,
    CellExclusion,
    compare,
    CompareError,
    ExcludedCell,
    Exclusion,
    from_dict,
    from_gdx,
    from_har,
    from_pyomo,
    Mapping,
    MappingError,
    Report,
    Scale,
    Solution,
    Tolerance,
    Unmatched,
)
```

## The command

`equilibria doctor` checks the installation and a model, and `equilibria compare` compares two
solutions. Their options stay. The text they print can change.

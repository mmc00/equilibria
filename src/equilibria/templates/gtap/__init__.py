"""GTAP CGE Template (Standard GTAP 7)

This package provides a complete GTAP CGE model implementation
following the GTAP Standard 7 specification with 9x10 base.

Modules:
    gtap_sets: GTAP set definitions
    gtap_parameters: GTAP parameters (elasticities, taxes, shares)
    gtap_contract: Contract and closure configurations
    gtap_model_equations: All GTAP Standard 7 model equations
    gtap_solver: Solver interface (IPOPT, PATH)

To load, build, shock and read a GTAP exercise, use the public door
:mod:`equilibria.gtap` (ADR-0012)::

    from equilibria.gtap import ClosureConfig, Exercise, GTAP, gtap_static, load, results

    ex = Exercise(
        GTAP(load("nus333"), ClosureConfig.gtap_default(), residual_region="ROW"),
        gtap_static("gtap", solve_check=True),
        shock={"imptx": {("USA", "MFG", "ROW"): 10.0}},
    )
    ex.run()
    results(ex)
"""

from equilibria.templates.gtap.altertax import (
    ALTERTAX_ELASTICITY_DEFAULTS,
    AltertaxElasticityOverrides,
    AltertaxRebalanceResult,
    apply_altertax_elasticities,
    rebalance_to_altertax_dataset,
)
from equilibria.templates.gtap.calibration_compare import (
    CalibrationDiff,
    collect_python_benchmark_levels,
    collect_python_calibration_maps,
    compare_calibration,
)
from equilibria.templates.gtap.gtap_contract import (
    GTAPBoundsConfig,
    GTAPClosureConfig,
    GTAPContract,
    GTAPEquationConfig,
    build_gtap_closure_config,
    build_gtap_contract,
    default_gtap_contract,
)
from equilibria.templates.gtap.gtap_parameters import (
    GAMSCalibrationDump,
    GTAPBenchmarkValues,
    GTAPCalibratedShares,
    GTAPElasticities,
    GTAPParameters,
    GTAPShareParameters,
    GTAPTaxRates,
)
from equilibria.templates.gtap.gtap_parity_pipeline import (
    GTAPGAMSReference,
    GTAPParityComparison,
    GTAPParityRunner,
    GTAPVariableSnapshot,
    compare_gtap_gams_parity,
    load_gtap_gams_reference,
    run_gtap_parity_test,
)
from equilibria.templates.gtap.gtap_sets import GTAPSets
from equilibria.templates.gtap.gtap_solver import GTAPSolver, SolverResult, SolverStatus
from equilibria.templates.gtap.shocks import apply_shock, shock_of, uniform

__all__ = [
    # Sets
    "GTAPSets",
    # Parameters
    "GTAPParameters",
    "GAMSCalibrationDump",
    "GTAPElasticities",
    "GTAPBenchmarkValues",
    "GTAPCalibratedShares",
    "GTAPTaxRates",
    "GTAPShareParameters",
    "CalibrationDiff",
    "compare_calibration",
    "collect_python_benchmark_levels",
    "collect_python_calibration_maps",
    # Contract
    "GTAPContract",
    "GTAPClosureConfig",
    "GTAPEquationConfig",
    "GTAPBoundsConfig",
    "build_gtap_closure_config",
    "build_gtap_contract",
    "default_gtap_contract",
    # Model
    "GTAPModelEquations",
    # Solver
    "GTAPSolver",
    "SolverResult",
    "SolverStatus",
    # Shocks
    "apply_shock",
    "shock_of",
    "uniform",
    # Parity
    "GTAPParityComparison",
    "GTAPParityRunner",
    "GTAPGAMSReference",
    "GTAPVariableSnapshot",
    "compare_gtap_gams_parity",
    "load_gtap_gams_reference",
    "run_gtap_parity_test",
    # Altertax
    "ALTERTAX_ELASTICITY_DEFAULTS",
    "AltertaxElasticityOverrides",
    "AltertaxRebalanceResult",
    "apply_altertax_elasticities",
    "rebalance_to_altertax_dataset",
]


def __getattr__(name: str):
    """Lazy load of the monolith.

    ``gtap_model_equations`` is a MANUAL REFERENCE (see its docstring): no gate
    except ``nl`` measures it, and the live path is the one composed from blocks.
    Importing it here eagerly made ANY ``import equilibria.templates.gtap``
    --including tests that only exercise blocks-- build that module.

    ``from equilibria.templates.gtap import GTAPModelEquations`` still works;
    only now the import is paid by whoever really uses it.
    """
    if name == "GTAPModelEquations":
        from equilibria.templates.gtap.gtap_model_equations import (
            GTAPModelEquations as _GME,
        )

        return _GME
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

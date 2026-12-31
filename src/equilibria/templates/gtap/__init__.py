"""GTAP CGE Template (Standard GTAP 7)

This package provides a complete GTAP CGE model implementation
following the GTAP Standard 7 specification with 9x10 base.

Modules:
    gtap_sets: GTAP set definitions
    gtap_parameters: GTAP parameters (elasticities, taxes, shares)
    gtap_contract: Contract and closure configurations
    gtap_block_model: the model, composed from the blocks of equilibria.blocks.gtap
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
from equilibria.templates.gtap.gtap_sets import GTAPSets
from equilibria.templates.gtap.gtap_solver import GTAPSolver, SolverResult, SolverStatus
from equilibria.templates.gtap.shocks import apply_shock, shock_of, uniform
from equilibria.templates.gtap.variable_snapshot import GTAPVariableSnapshot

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
    # Contract
    "GTAPContract",
    "GTAPClosureConfig",
    "GTAPEquationConfig",
    "GTAPBoundsConfig",
    "build_gtap_closure_config",
    "build_gtap_contract",
    "default_gtap_contract",
    # Solver
    "GTAPSolver",
    "SolverResult",
    "SolverStatus",
    # Shocks
    "apply_shock",
    "shock_of",
    "uniform",
    "GTAPVariableSnapshot",
    # Altertax
    "ALTERTAX_ELASTICITY_DEFAULTS",
    "AltertaxElasticityOverrides",
    "AltertaxRebalanceResult",
    "apply_altertax_elasticities",
    "rebalance_to_altertax_dataset",
]

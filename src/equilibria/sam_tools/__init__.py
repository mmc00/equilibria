"""SAM transformation pipeline utilities.

This module provides tools for:
- Parsing and exporting SAM (Social Accounting Matrix) data
- Converting MIP (Input-Output Matrix) to SAM
- Balancing matrices using RAS, GRAS, and other methods
- Loading and validating MIP data from Excel

Key functions:
- mip_to_sam: Convert MIP to SAM with flexible balancing
- sam_from_gtap: A region's SAM from a GTAP database
- ieem_to_pep: Convert IEEM SAM to PEP format
- load_mip_excel: Load MIP from Excel with auto-detection
- validate_mip_balances: Check MIP balance constraints
"""

from equilibria.babel.sam import SAM
from equilibria.sam_tools.api import (
    BalancingMethod,
    IEEMToPEPResult,
    MIPToSAMResult,
    ieem_to_pep,
    mip_to_sam,
)
from equilibria.sam_tools.audit import AnchorSpec, AuditResult, audit_sam
from equilibria.sam_tools.balancing import (
    MIPBalanceResult,
    RASBalancer,
    RASBalanceResult,
    balance_mip_entropy,
    balance_mip_gras,
    balance_mip_ras,
    balance_mip_sut_ras,
    gras_balance,
    ras_balance,
)
from equilibria.sam_tools.balancing_methods import (
    GRAS,
    IPFP,
    RAS,
    BalancedTable,
    Balancer,
    FilledRAS,
    SignedRAS,
)
from equilibria.sam_tools.enums import (
    IPFPSupportMode,
    IPFPTargetMode,
    RASMode,
    SAMFormat,
    WorkflowOperation,
)
from equilibria.sam_tools.gtap import GTAPDatabase, sam_from_gtap
from equilibria.sam_tools.mip_loader import (
    MIPConfig,
    MIPData,
    load_mip_excel,
    mip_summary,
    validate_mip_balances,
)
from equilibria.sam_tools.parsers import export_sam, parse_sam

__all__ = [
    # Core SAM class
    "SAM",
    # Universal audit
    "audit_sam",
    "AnchorSpec",
    "AuditResult",
    # Parsing and export
    "parse_sam",
    "export_sam",
    # API functions
    "ieem_to_pep",
    "IEEMToPEPResult",
    "mip_to_sam",
    "MIPToSAMResult",
    "BalancingMethod",
    # A SAM from a GTAP database
    "sam_from_gtap",
    "GTAPDatabase",
    # MIP loading
    "MIPData",
    "MIPConfig",
    "load_mip_excel",
    "validate_mip_balances",
    "mip_summary",
    # Balancing
    "Balancer",
    "BalancedTable",
    "RAS",
    "GRAS",
    "SignedRAS",
    "FilledRAS",
    "IPFP",
    "RASBalancer",
    "RASBalanceResult",
    "MIPBalanceResult",
    "ras_balance",
    "gras_balance",
    "balance_mip_ras",
    "balance_mip_gras",
    "balance_mip_sut_ras",
    "balance_mip_entropy",
    # Enums
    "SAMFormat",
    "WorkflowOperation",
    "RASMode",
    "IPFPTargetMode",
    "IPFPSupportMode",
]

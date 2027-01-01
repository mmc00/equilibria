"""MANAGE's model-specific blocks, by group of the design's equation inventory
(specs/templates/manage/changes/manage-template/design.md)."""

from equilibria.blocks.base import Block
from equilibria.templates.manage.blocks.border import (
    TRADE_FAMILIES,
    ManageBorder,
    trade_group,
)
from equilibria.templates.manage.blocks.capital import (
    CAPITAL_FAMILIES,
    CAPITAL_VARIABLES,
    ManageCapital,
)
from equilibria.templates.manage.blocks.demography import (
    DEMOGRAPHY_FAMILIES,
    DEMOGRAPHY_VARIABLES,
    ManageDemography,
)
from equilibria.templates.manage.blocks.emissions import (
    EMISSION_FAMILIES,
    EMISSION_VARIABLES,
    ManageEmissions,
)
from equilibria.templates.manage.blocks.factors import (
    FACTOR_FAMILIES,
    ManageFactorSupply,
    factor_group,
)
from equilibria.templates.manage.blocks.final_demand import (
    FINAL_DEMAND_FAMILIES,
    ManageFinalDemand,
    demand_tree,
    final_demand_group,
    household_demand,
)
from equilibria.templates.manage.blocks.funds import (
    FUNDS_FAMILIES,
    FUNDS_VARIABLES,
    ManageFunds,
)
from equilibria.templates.manage.blocks.government import (
    GOVERNMENT_FAMILIES,
    GOVERNMENT_VARIABLES,
    ManageGovernment,
)
from equilibria.templates.manage.blocks.income import (
    INCOME_FAMILIES,
    INCOME_VARIABLES,
    ManageIncome,
)
from equilibria.templates.manage.blocks.macro import (
    MACRO_FAMILIES,
    MACRO_VARIABLES,
    ManageMacro,
)
from equilibria.templates.manage.blocks.make import MAKE_FAMILIES, ManageMake
from equilibria.templates.manage.blocks.production import (
    PRODUCTION_FAMILIES,
    ManageProduction,
    production_group,
    production_tree,
)
from equilibria.templates.manage.blocks.reporting import (
    REPORT_FAMILIES,
    REPORT_VARIABLES,
    ManageReporting,
)
from equilibria.templates.manage.blocks.vintages import (
    ONE_CAPITAL_FAMILIES,
    VINTAGE_FAMILIES,
    ManageVintages,
    vintage_group,
)
from equilibria.templates.manage.calibration import Calibration

INSTITUTION_FAMILIES: tuple[str, ...] = (
    *INCOME_FAMILIES,
    *GOVERNMENT_FAMILIES,
    *FUNDS_FAMILIES,
)


def institution_group(cal: Calibration) -> tuple[Block, ...]:
    """The blocks of groups E, F and G, from the calibration."""
    inputs = cal.block_inputs()
    values, start = inputs["values"], inputs["start"]
    return (
        ManageIncome(values=values, start=start),
        ManageGovernment(values=values, start=start),
        ManageFunds(values=values, start=start),
    )


MACRO_GROUP_FAMILIES: tuple[str, ...] = (
    *CAPITAL_FAMILIES,
    *MACRO_FAMILIES,
    *DEMOGRAPHY_FAMILIES,
)


def macro_group(cal: Calibration) -> tuple[Block, ...]:
    """The blocks of groups H, J and K, from the calibration."""
    inputs = cal.block_inputs()
    values, start = inputs["values"], inputs["start"]
    return (
        ManageCapital(values=values, start=start),
        ManageMacro(values=values, start=start),
        ManageDemography(values=values, start=start),
    )


REPORTING_GROUP_FAMILIES: tuple[str, ...] = (*EMISSION_FAMILIES, *REPORT_FAMILIES)


def reporting_group(cal: Calibration) -> tuple[Block, ...]:
    """The blocks of groups L and M, from the calibration."""
    inputs = cal.block_inputs()
    values, start = inputs["values"], inputs["start"]
    return (
        ManageEmissions(values=values, start=start),
        ManageReporting(values=values, start=start),
    )


__all__ = [
    "EMISSION_FAMILIES",
    "EMISSION_VARIABLES",
    "REPORT_FAMILIES",
    "REPORT_VARIABLES",
    "REPORTING_GROUP_FAMILIES",
    "ManageEmissions",
    "ManageReporting",
    "reporting_group",
    "CAPITAL_FAMILIES",
    "CAPITAL_VARIABLES",
    "DEMOGRAPHY_FAMILIES",
    "DEMOGRAPHY_VARIABLES",
    "MACRO_FAMILIES",
    "MACRO_GROUP_FAMILIES",
    "MACRO_VARIABLES",
    "ManageCapital",
    "ManageDemography",
    "ManageMacro",
    "macro_group",
    "FACTOR_FAMILIES",
    "FINAL_DEMAND_FAMILIES",
    "FUNDS_FAMILIES",
    "FUNDS_VARIABLES",
    "GOVERNMENT_FAMILIES",
    "GOVERNMENT_VARIABLES",
    "INCOME_FAMILIES",
    "INCOME_VARIABLES",
    "INSTITUTION_FAMILIES",
    "MAKE_FAMILIES",
    "PRODUCTION_FAMILIES",
    "TRADE_FAMILIES",
    "ManageBorder",
    "ManageFactorSupply",
    "ManageFinalDemand",
    "ManageFunds",
    "ManageGovernment",
    "ManageIncome",
    "ManageMake",
    "ManageProduction",
    "demand_tree",
    "factor_group",
    "final_demand_group",
    "household_demand",
    "institution_group",
    "production_group",
    "production_tree",
    "trade_group",
    "ONE_CAPITAL_FAMILIES",
    "VINTAGE_FAMILIES",
    "ManageVintages",
    "vintage_group",
]

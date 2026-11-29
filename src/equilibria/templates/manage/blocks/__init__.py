"""MANAGE's model-specific blocks, by group of the design's equation inventory
(specs/templates/manage/changes/manage-template/design.md)."""

from equilibria.templates.manage.blocks.border import (
    TRADE_FAMILIES,
    ManageBorder,
    trade_group,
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
from equilibria.templates.manage.blocks.make import MAKE_FAMILIES, ManageMake
from equilibria.templates.manage.blocks.production import (
    PRODUCTION_FAMILIES,
    ManageProduction,
    production_group,
    production_tree,
)

__all__ = [
    "FACTOR_FAMILIES",
    "FINAL_DEMAND_FAMILIES",
    "MAKE_FAMILIES",
    "PRODUCTION_FAMILIES",
    "TRADE_FAMILIES",
    "ManageBorder",
    "ManageFactorSupply",
    "ManageFinalDemand",
    "ManageMake",
    "ManageProduction",
    "demand_tree",
    "factor_group",
    "final_demand_group",
    "household_demand",
    "production_group",
    "production_tree",
    "trade_group",
]

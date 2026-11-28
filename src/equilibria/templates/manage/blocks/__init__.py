"""MANAGE's model-specific blocks, by group of the design's equation inventory
(specs/templates/manage/changes/manage-template/design.md)."""

from equilibria.templates.manage.blocks.border import (
    TRADE_FAMILIES,
    ManageBorder,
    trade_group,
)
from equilibria.templates.manage.blocks.make import MAKE_FAMILIES, ManageMake
from equilibria.templates.manage.blocks.production import (
    PRODUCTION_FAMILIES,
    ManageProduction,
    production_group,
    production_tree,
)

__all__ = [
    "MAKE_FAMILIES",
    "PRODUCTION_FAMILIES",
    "TRADE_FAMILIES",
    "ManageBorder",
    "ManageMake",
    "ManageProduction",
    "production_group",
    "production_tree",
    "trade_group",
]

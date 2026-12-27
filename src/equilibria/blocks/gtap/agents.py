"""Labels of the GTAP final demand agents.

They are domain vocabulary — the four literals the dataset indexes final demand
with — and the three layers read them: `blocks/`, `solver/` and `templates/`.
They lived in `templates/gtap/gtap_parameters.py`, which forced
`blocks/gtap/_derived_params.py` to import UPWARD (blocks -> templates) with
deferred imports inside functions to break the cycle.

They live here, in the low layer that needs them; `gtap_parameters` re-exports
them so as not to break anyone (it is where the ~10 current consumers look for
them).
"""

from __future__ import annotations

GTAP_HOUSEHOLD_AGENT = "hhd"
GTAP_GOVERNMENT_AGENT = "gov"
GTAP_INVESTMENT_AGENT = "inv"
GTAP_MARGIN_AGENT = "tmg"

#: Canonical order of the aggregate agents set (activities + final demand).
GTAP_FINAL_DEMAND_AGENTS = (
    GTAP_HOUSEHOLD_AGENT,
    GTAP_GOVERNMENT_AGENT,
    GTAP_INVESTMENT_AGENT,
    GTAP_MARGIN_AGENT,
)

__all__ = [
    "GTAP_FINAL_DEMAND_AGENTS",
    "GTAP_GOVERNMENT_AGENT",
    "GTAP_HOUSEHOLD_AGENT",
    "GTAP_INVESTMENT_AGENT",
    "GTAP_MARGIN_AGENT",
]

"""simple_open's prep snapshot cases (MAR-218): the default recipe with the tariff
abolition, as ``test_driver_run.py`` runs it. Read by ``test_simple_open_prep_snapshot.py``
and ``scripts/dev/regen_prep_snapshot.py --template simple_open``."""

from __future__ import annotations

from typing import Any

from equilibria.sources import dataset_dir

FIXTURE = dataset_dir("hosoe_2x2_equilibria_prep_snapshot") / "prep_snapshot.json"
CASES = {"default": {"tau_m": 0.0}}


def case_run(case: str, template: Any = None) -> tuple[Any, Any, Any]:
    from equilibria.templates.simple_open import SimpleOpenEconomy

    template = template or SimpleOpenEconomy()
    return template, template.default_recipe(), CASES[case]


def seam() -> None:
    """simple_open has no seam of its own: ``fake_solver_recipe`` skips its solves."""
    return None

"""``equilibria doctor``: print the dependency checks; exit 1 if a solve cannot run."""

from __future__ import annotations

import click

from equilibria.doctor.dependencies import MISSING, check_dependencies
from equilibria.doctor.table import print_checks


@click.command("doctor")
def doctor_command() -> None:
    """Check that PATH, its license and the solver packages are installed."""
    checks = check_dependencies()
    print_checks(checks, heading=">_ equilibria doctor", bad="MISSING")
    if any(c.status == MISSING for c in checks):
        raise SystemExit(1)

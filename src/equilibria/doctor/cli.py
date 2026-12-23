"""``equilibria doctor``: print the dependency checks; exit 1 if a solve cannot run.
``--gtap DATA`` checks the GTAP v7 model on a dataset instead; exit 1 if one fails."""

from __future__ import annotations

import click

from equilibria.doctor.dependencies import MISSING, check_dependencies
from equilibria.doctor.table import print_checks


@click.command("doctor")
@click.option(
    "--gtap",
    "data",
    metavar="DATA",
    help="Check the GTAP v7 model on DATA instead: a bundled base (nus333) or a "
    "folder with basedata.har, sets.har and default.prm. Needs the JAX backend.",
)
def doctor_command(data: str | None) -> None:
    """Check that PATH, its license and the solver packages are installed."""
    if data is None:
        checks = check_dependencies()
        print_checks(checks, heading=">_ equilibria doctor", bad="MISSING")
    else:
        from equilibria.doctor.gtap import check_gtap

        try:
            checks = check_gtap(data)
        except FileNotFoundError as exc:
            raise click.ClickException(str(exc)) from exc
        except ImportError as exc:
            raise click.ClickException(
                f"{exc}. The model checks run on the JAX backend: install the jax extra"
            ) from exc
        print_checks(checks, heading=f">_ equilibria doctor  ::  {data}", bad="FAILED")
    if any(c.status == MISSING for c in checks):
        raise SystemExit(1)

"""``equilibria doctor``: print the dependency checks; exit 1 if a solve cannot run.
``equilibria doctor MODEL [DATA]`` checks a model on a dataset; exit 1 if one fails."""

from __future__ import annotations

import click

from equilibria.doctor.cases import CASES, check_model
from equilibria.doctor.dependencies import MISSING, check_dependencies
from equilibria.doctor.table import print_checks


@click.command("doctor")
@click.argument("model", required=False, type=click.Choice(list(CASES)))
@click.argument("data", required=False)
def doctor_command(model: str | None, data: str | None) -> None:
    """Check that PATH, its license and the solver packages are installed.

    With a MODEL, check instead that the model is right on DATA (a dataset name or a
    folder with your own; by default the one shipped with it): the data are an
    equilibrium, the equations hold after a shock, Walras' law holds, and prices scale
    with the numeraire while quantities stay.
    """
    if model is None:
        checks = check_dependencies()
        print_checks(checks, heading=">_ equilibria doctor", bad="MISSING")
    else:
        try:
            checks = check_model(model, data)
        except (FileNotFoundError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        except ImportError as exc:
            raise click.ClickException(
                f"{exc}. Install what the model solves with: pip install "
                '"equilibria[family]" (JAX) or "equilibria[pyomo]"'
            ) from exc
        heading = f">_ equilibria doctor  ::  {model} {data or ''}".rstrip()
        print_checks(checks, heading=heading, bad="FAILED")
    if any(c.status == MISSING for c in checks):
        raise SystemExit(1)

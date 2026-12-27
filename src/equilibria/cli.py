"""The ``equilibria`` command: one group with the subcommands ``compare`` and ``doctor``."""

from __future__ import annotations

import click

from equilibria.compare.cli import compare_command
from equilibria.doctor.cli import doctor_command


@click.group()
def main() -> None:
    """equilibria: check an installation or a model, and compare two solutions."""


main.add_command(compare_command)
main.add_command(doctor_command)

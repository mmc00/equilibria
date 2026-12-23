"""Diagnostics for the user's installation and their run.

``check_dependencies()`` lists what a solve needs (PATH and its license, the
Python packages, the optional accelerators), found or not, with how to fix
it. ``equilibria doctor`` prints the same list.

``check_run(exercise)`` says whether each solved period is an answer (Walras, unmet
equations, prices on their floor), from what the run itself measured;
``diagnose(exercise)`` prints it.
"""

from equilibria.doctor.dependencies import MISSING, OK, WARN, Check, check_dependencies
from equilibria.doctor.run import check_run, diagnose

__all__ = [
    "MISSING",
    "OK",
    "WARN",
    "Check",
    "check_dependencies",
    "check_run",
    "diagnose",
]

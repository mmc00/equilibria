"""Pyomo imports scipy.stats, scipy.integrate and scipy.spatial whenever scipy is around
(``pyomo.common.dependencies._finalize_scipy``); equilibria uses none of them. Importing
equilibria leaves them deferred: the module objects exist, their code runs on first use."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyomo")


def _run(code: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_pyomo_after_equilibria_leaves_the_scipy_extras_unloaded():
    out = _run(
        """
        import importlib.util, sys
        import equilibria
        import pyomo.environ
        import scipy.sparse
        from equilibria._lazy_imports import _Deferred as lazy
        print(sorted(n for n in ("scipy.stats", "scipy.integrate", "scipy.spatial")
                     if type(sys.modules[n]) is lazy))
        """
    )
    assert out == "['scipy.integrate', 'scipy.spatial', 'scipy.stats']"


def test_a_deferred_module_works_on_first_use():
    out = _run(
        """
        import equilibria, pyomo.environ
        import scipy.stats
        from scipy.integrate import quad
        print(scipy.stats.norm.cdf(0.0), round(quad(lambda x: x, 0, 1)[0], 12))
        """
    )
    assert out == "0.5 0.5"


def test_a_submodule_of_a_deferred_package_runs_the_package_first():
    out = _run(
        """
        import equilibria, pyomo.environ
        import scipy.spatial.distance as d
        from scipy.spatial import KDTree
        print(d.minkowski([0, 0], [3, 4]), KDTree([[0, 0], [1, 1]]).query([0.9, 0.9])[1])
        """
    )
    assert out == "5.0 1"


def test_reading_a_har_leaves_pandas_unloaded_and_pandas_works_on_use():
    out = _run(
        """
        import sys
        import equilibria
        from equilibria._lazy_imports import _Deferred
        from equilibria.babel.har.reader import read_har
        before = type(sys.modules["pandas"]) is _Deferred
        import pandas as pd
        from equilibria.babel import SAM
        print(before, pd.DataFrame({"a": [1, 2]}).shape, SAM.__name__)
        """
    )
    assert out == "True (2, 1) SAM"

"""SIMPLE's data: the model HAR of each dataset, read into arrays and sets."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.templates.horridge_simple.data import DATASETS, load_simple


def test_small_dataset_values() -> None:
    d = load_simple("horridge_simple")
    assert d.coms == ("agr", "min", "mnf", "rsd", "srv")
    assert d.inds == d.coms
    assert d.locfin == ("Hou", "Gov", "Inv")
    assert d.users == (*d.coms, "Hou", "Gov", "Inv", "Exp")
    assert d.facs == ("Capital", "Labor")
    assert d.use.shape == (5, 2, 9)
    assert d.factor.shape == (2, 5)
    np.testing.assert_array_equal(d.sigma, [2, 1, 2, 0, 1])
    assert d.use[2, 0, 7] == 98.0  # USE(mnf, dom, Inv)
    assert d.factor[1, 4] == 71.0  # FACTOR(Labor, srv)
    assert d.factor[1, 3] == 0.0  # no labor in rsd


@pytest.mark.parametrize(
    ("dataset", "n"),
    [("horridge_simple_d050", 50), ("horridge_simple_d100", 100)],
)
def test_big_datasets_shapes(dataset: str, n: int) -> None:
    d = load_simple(dataset)
    assert len(d.coms) == n
    assert d.use.shape == (n, 2, n + 4)
    assert d.factor.shape == (2, n)
    assert d.use.dtype == np.float64


@pytest.mark.parametrize("dataset", DATASETS)
def test_data_balance(dataset: str) -> None:
    """The TABLO's assertion: costs equal domestic sales in every sector (float32
    data: 1e-7 relative)."""
    d = load_simple(dataset)
    diff = d.costs()[: len(d.inds)] - d.sales()[:, 0]
    assert np.max(np.abs(diff) / d.sales()[:, 0]) < 1e-6
    assert not d.use[:, 1, -1].any()  # no imported exports

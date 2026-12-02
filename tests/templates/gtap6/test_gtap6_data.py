"""GTAP 6.2's data: sets, the 25 value headers and the 11 parameters of a
dataset, read as float64 (values typed by hand from the HAR files)."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.templates.gtap6.data import DATASETS, load_gtap6


def test_3x3_sets() -> None:
    d = load_gtap6("gtap6_3x3")
    assert d.reg == ("USA", "EU_28", "ROW")
    assert d.trad == ("Food", "Mnfcs", "Svces")
    assert d.marg == ("Svces",)
    assert d.nmrg == ("Food", "Mnfcs")
    assert d.cgds == ("cgds",)
    assert d.endw == ("Land", "UnSkLab", "SkLab", "Capital", "NatRes")
    assert d.endws == ("Land", "NatRes")
    assert d.endwm == ("UnSkLab", "SkLab", "Capital")
    assert d.endwc == ("Capital",)  # the TABLO's "(capital)", any case
    assert d.prod == ("Food", "Mnfcs", "Svces", "cgds")
    assert d.demd == ("Land", "UnSkLab", "SkLab", "Capital", "NatRes",
                      "Food", "Mnfcs", "Svces")  # fmt: skip
    assert d.nsav == (*d.demd, "cgds")


def test_3x3_values() -> None:
    d = load_gtap6("gtap6_3x3")
    assert d.vdfm.dtype == np.float64
    assert d.vdfm.shape == (3, 4, 3)
    assert d.vfm.shape == (5, 4, 3)
    assert d.vtwr.shape == (1, 3, 3, 3)
    assert d.vdfm[0, 0, 0] == pytest.approx(542355.0)
    assert d.vims[0, 1, 0] == pytest.approx(28559.936, rel=1e-7)
    assert d.save[0] == pytest.approx(1.5807856e06, rel=1e-7)
    np.testing.assert_array_equal(d.dparsum, [1.0, 1.0, 1.0])
    assert int((d.vfm == 0).sum()) == 24
    assert int((d.vtwr == 0).sum()) == 11


def test_3x3_parameters() -> None:
    d = load_gtap6("gtap6_3x3")
    np.testing.assert_array_equal(d.slug, [1, 0, 0, 0, 1])
    np.testing.assert_allclose(d.etrae, [-1.0, 0, 0, 0, -0.001], rtol=1e-7)
    np.testing.assert_array_equal(d.esubt, [0, 0, 0, 0])
    assert d.esubva[3] == 1.0  # cgds
    assert d.esubd[0] == pytest.approx(2.4295113, rel=1e-7)
    np.testing.assert_array_equal(d.rorflex, [10, 10, 10])
    assert d.rordelta == 1
    assert d.incpar[0, 0] == pytest.approx(0.380729, rel=1e-6)
    assert d.subpar[0, 0] == pytest.approx(0.25939685, rel=1e-7)


def test_10x7() -> None:
    d = load_gtap6("gtap6_10x7")
    assert d.reg == ("USA", "EU_28", "CHN", "JPN", "IND", "SSA", "ROW")
    assert len(d.trad) == 10 and d.marg == ("Svces",)
    assert d.vdfm.shape == (10, 11, 7)
    assert d.vdfm[0, 0, 0] == pytest.approx(1903.8391, rel=1e-7)
    assert int((d.vfm == 0).sum()) == 133
    assert int((d.vtwr == 0).sum()) == 88
    assert d.incpar[0, 0] == pytest.approx(1e-6)


def test_datasets() -> None:
    assert DATASETS == ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")

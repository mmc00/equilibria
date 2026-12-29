"""``load(..., drop_below=)`` leaves out tiny activities and keeps the accounts (MAR-370).

Every base read here goes through ``check_basedata`` a second time after the drop, so a
base that does not balance does not load."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from equilibria.babel.har import read_har
from equilibria.gtap import load
from equilibria.sources import dataset_dir
from equilibria.templates.gtap import gtap_drop_tiny
from equilibria.templates.gtap.gtap_data_checks import check_basedata
from equilibria.templates.gtap.gtap_drop_tiny import drop_tiny
from equilibria.templates.gtap.gtap_sets import GTAPSets

#: gtap7_15x10 has three activities under 1,000 million dollars (143 to 497).
DS, LIMIT = "gtap7_15x10", 1000.0


@pytest.fixture(scope="module")
def base() -> tuple[dict, GTAPSets, Path]:
    folder = dataset_dir(DS)
    if not (folder / "basedata.har").exists():
        pytest.skip(f"{DS} not present")
    sets = GTAPSets()
    sets.load_from_har(folder / "sets.har", default_path=folder / "default.prm")
    return read_har(folder / "basedata.har"), sets, folder / "basedata.har"


def _sales(headers: Any) -> np.ndarray:
    return np.asarray(headers["MAKB"].array, dtype=float).sum(0)


def _dropped(base: Any, limit: float = LIMIT) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return drop_tiny(base[0], base[1], limit)


def test_the_accounts_hold_without_the_tiny_activities(base):
    headers, sets, path = base
    out = _dropped(base)
    before, after = _sales(headers), _sales(out)
    tiny = (before > 0) & (before < LIMIT)
    assert tiny.sum() == 3
    assert (after[tiny] == 0).all() and (after[~tiny & (before > 0)] > 0).all()
    check_basedata(out, sets, path)


def test_without_the_balancing_step_the_accounts_do_not_hold(base, monkeypatch):
    monkeypatch.setattr(gtap_drop_tiny, "_balance", lambda *a: 0.0)
    with pytest.raises(ValueError, match="the data are wrong"):
        check_basedata(_dropped(base), base[1], base[2])


def test_the_tax_rates_do_not_move(base):
    headers, out = base[0], _dropped(base)
    pairs = [("VMSB", "VCIF"), ("VFOB", "VXSB"), ("MAKS", "MAKB"),
             ("EVFP", "EVFB"), ("VDPP", "VDPB"), ("VMFP", "VMFB")]  # fmt: skip
    for top, bottom in pairs:
        t0, b0, t1, b1 = (
            np.asarray(h[k].array, dtype=float)
            for h in (headers, out)
            for k in (top, bottom)
        )
        on = (b0 > 1e-3) & (b1 > 1e-3)
        assert np.allclose(t1[on] / b1[on], t0[on] / b0[on], rtol=2e-6), top


def test_large_flows_hardly_move(base):
    headers, out = base[0], _dropped(base)
    x0, x1 = (np.asarray(h["VXSB"].array, dtype=float) for h in (headers, out))
    big = x0 > 1e4
    assert (np.abs(x1 - x0)[big] / x0[big]).max() < 0.01


def test_nothing_under_the_limit_leaves_the_base_as_it_is(base):
    out = drop_tiny(base[0], base[1], 1.0)
    assert all(out[k] is h for k, h in base[0].items())


def test_the_input_is_not_changed(base):
    kept = {k: np.array(h.array, copy=True) for k, h in base[0].items()}
    _dropped(base)
    assert all(np.array_equal(kept[k], h.array) for k, h in base[0].items())


def test_a_limit_that_is_not_positive_is_refused(base):
    with pytest.raises(ValueError, match="above 0"):
        drop_tiny(base[0], base[1], 0.0)


def test_load_drops_them_and_says_which(base):
    with pytest.warns(UserWarning, match="3 activities that sell less than 1000 "):
        params = load(DS, drop_below=LIMIT)
    whole = load(DS)
    made, all_made = (
        {(r, a) for (r, a, _), v in p.benchmark.makb.items() if v > 0}
        for p in (params, whole)
    )
    assert len(all_made - made) == 3 and not made - all_made


def test_load_without_a_limit_drops_nothing():
    a, b = load("gtap7_3x3"), load("gtap7_3x3", drop_below=None)
    assert dict(a.benchmark.vxsb) == dict(b.benchmark.vxsb)

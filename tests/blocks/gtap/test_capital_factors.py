"""Capital is a set of factors (``sets.cap``, GAMS ``cap(fp)``, TABLO ``ENDWC``).

A capital factor with a name of its own (``CapRes``) must give the same rows as the
same data with the name ``Capital``; before, ``eq_arent`` became ``arent = 0`` and
``eq_kstock`` was dropped, with no error. No solver: gtap7_3x3.
"""

import dataclasses

import pytest

from equilibria.sources import dataset_dir

DATASET = dataset_dir("gtap7_3x3")
NEW = "CapRes"


def _params():
    from equilibria.templates.gtap import GTAPParameters

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DATASET / "basedata.har",
        sets_path=DATASET / "sets.har",
        default_path=DATASET / "default.prm",
        baserate_path=DATASET / "baserate.har",
    )
    return p


def _rename(x):
    """``x`` with the factor ``Capital`` called ``CapRes``, in every key and list."""
    if isinstance(x, str):
        return NEW if x == "Capital" else x
    if isinstance(x, dict):
        for k in list(x):
            v = x.pop(k)
            x[_rename(k)] = _rename(v)
        return x
    if isinstance(x, list):
        x[:] = [_rename(v) for v in x]
        return x
    if isinstance(x, tuple):
        return tuple(_rename(v) for v in x)
    if dataclasses.is_dataclass(x):
        for f in dataclasses.fields(x):
            setattr(x, f.name, _rename(getattr(x, f.name)))
    return x


def _single_period(p):
    from equilibria.templates.gtap.gtap_block_model import build_block_single_period
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    gc = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=False,
        numeraire="pnum",
    )
    return build_block_single_period(p, p.sets, gc, list(p.sets.r)[-1])


def test_a_capital_factor_with_another_name_keeps_its_rows():
    from pyomo.environ import value

    from equilibria.blocks.gtap.capflex_risk import capflex_risk_from_data

    want_p, got_p = _params(), _rename(_params())
    got_p.sets.cap = [NEW]
    want, got = _single_period(want_p), _single_period(got_p)

    for eq in ("eq_arent", "eq_kstock"):
        a, b = getattr(want, eq), getattr(got, eq)
        assert len(a) == len(list(want.r)) and list(a) == list(b)
        for r in a:
            assert value(b[r].body) == pytest.approx(value(a[r].body), rel=1e-12)
            assert str(b[r].expr) == str(a[r].expr).replace("Capital", NEW)
    assert capflex_risk_from_data(got_p) == capflex_risk_from_data(want_p)


def test_without_a_known_capital_factor_the_build_stops():
    with pytest.raises(ValueError, match=r"sets\.cap"):
        _single_period(_rename(_params()))


def test_a_capital_factor_that_is_not_a_factor_is_an_error():
    p = _params()
    p.sets.cap = ["Capitol"]
    with pytest.raises(ValueError, match="Capitol"):
        _single_period(p)


def test_two_capital_factors():
    from equilibria.blocks.gtap._derived_params import capital_factors

    p = _params()
    p.sets.cap = ["NatRes", "Capital"]
    assert capital_factors(p.sets) == ["Capital", "NatRes"]

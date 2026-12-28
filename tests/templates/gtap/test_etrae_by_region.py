"""ETRAE(e, r), the CET elasticity of a sluggish factor, belongs to each region.

TABLO and GAMS index it by region; the loader kept one value by factor, the average
of the regions. No solver: gtap7_3x3 with another ETRE in one region.
"""

import re

import pytest

from equilibria.sources import dataset_dir

DATASET = dataset_dir("gtap7_3x3")


def _params(monkeypatch: pytest.MonkeyPatch | None = None, new: dict | None = None):
    """gtap7_3x3, with ``new = {(factor, region): ETRE}`` written over its default.prm."""
    import equilibria.babel.har as har
    from equilibria.templates.gtap import GTAPParameters

    if monkeypatch is not None and new:
        read = har.read_har

        def patched(path, *args, **kwargs):
            data = read(path, *args, **kwargs)
            if "ETRE" in data:
                array = data["ETRE"].array.copy()
                endw, reg = (
                    [str(x).strip() for x in s] for s in data["ETRE"].set_elements
                )
                for (f, r), x in new.items():
                    array[endw.index(f), reg.index(r)] = x
                data["ETRE"].array = array
            return data

        monkeypatch.setattr(har, "read_har", patched)
    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DATASET / "basedata.har",
        sets_path=DATASET / "sets.har",
        default_path=DATASET / "default.prm",
        baserate_path=DATASET / "baserate.har",
    )
    return p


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


def _land_exponents(m) -> dict[str, set[float]]:
    """``{region: the exponents of pft in its eq_pfeq rows of Land}``."""
    out: dict[str, set[float]] = {}
    for (r, f, _), row in m.eq_pfeq.items():
        if f == "Land":
            out.setdefault(r, set()).update(
                float(x)
                for x in re.findall(r"pft\[[^]]*\]\*\*\(?(-?[\d.e+-]+)", str(row.expr))
            )
    return out


def test_each_region_keeps_its_own_elasticity(monkeypatch):
    first, second = list(_params().sets.r)[:2]
    p = _params(monkeypatch, {("Land", first): -0.25, ("Land", second): -0.5})
    exponents = _land_exponents(_single_period(p))
    assert exponents[first] == {0.25}
    assert exponents[second] == {0.5}


def test_the_factor_alone_sets_every_region():
    p = _params()
    p.elasticities.etrae["Land"] = -0.25
    assert _land_exponents(_single_period(p)) == {r: {0.25} for r in p.sets.r}

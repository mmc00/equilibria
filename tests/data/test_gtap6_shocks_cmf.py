"""data/gtap6_shocks/cmf: the 30 .cmf files of the GTAP 6.2 GEMSIM references (MAR-274).

Each is the Purdue package's init.cmf with the data files, the method, the shock
and (for ``unemp``) one swap changed. The cells must exist in the dataset they
run on (names differ between aggregations), and the tariff and export-tax cells
must have a base rate to cut.
"""

from __future__ import annotations

import importlib.util
import re
import sys

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT, load_source


def _load(name: str):
    key = f"gtap6_shocks_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            key, DATA_ROOT / "gtap6_shocks" / "tools" / f"{name}.py"
        )
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


gen = _load("make_cmf")
MODEL = DATA_ROOT / "gtap6" / "gempack_purdue62"
DATASETS = ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")
SHOCKS = ("numeraire", "tariff", "prod", "endow", "exptax")
CASES = [(d, s, c) for d in DATASETS for s in SHOCKS for c in ("std", "unemp")]

# the sets.har header each argument of a shocked or swapped variable runs over
# (gtap.tab: H1 REG, H2 TRAD_COMM, H6 ENDW_COMM, H9 CGDS_COMM)
ARG_SETS = {
    "tms": (("H2",), ("H1",), ("H1",)),
    "txs": (("H2",), ("H1",), ("H1",)),
    "aoall": (("H2", "H9"), ("H1",)),  # PROD_COMM
    "qo": (("H2", "H9", "H6"), ("H1",)),  # NSAV_COMM
    "pfactreal": (("H6",), ("H1",)),
}


def _lines(text: str) -> list[str]:
    return [ln.split("!", 1)[0].strip() for ln in text.split("\r\n")]


def _block(lines: list[str], head: str) -> list[str]:
    i = lines.index(head)
    j = next(k for k in range(i, len(lines)) if ";" in lines[k])
    return [ln for ln in lines[i + 1 : j] if ln]


def _init_closure() -> tuple[set[str], set[str], set[str]]:
    """init.cmf's exogenous names, endogenous names, and the commented-out ones."""
    raw = (MODEL / "init.cmf").read_bytes().decode("ascii").split("\r\n")
    plain = [ln.split("!", 1)[0].strip() for ln in raw]
    exo = {ln.split("(")[0] for ln in _block(plain, "exogenous")}
    endo = {ln.split("(")[0] for ln in _block(plain, "endogenous")}
    commented = {
        m.group(1)
        for ln in raw
        if (m := re.match(r"\s*!\s*(\w+)\s+(?:omitted|\w+\s+backsolved)\s*$", ln))
    }
    return exo, endo, commented


def _tab_variables() -> set[str]:
    text = (MODEL / "gtap.tab").read_bytes().decode("ascii")
    text = re.sub(r"![^!]*!", " ", text)  # TABLO comments, !< ... >! included
    text = re.sub(r"#[^#]*#", " ", text)  # labels
    return set(
        re.findall(r"(?im)^\s*Variable\b\s*(?:\([^)]*\)\s*)*([A-Za-z]\w*)", text)
    )


def test_the_committed_files_are_what_make_cmf_writes() -> None:
    assert gen.main(["--check"]) == 0
    written = set((DATA_ROOT / gen.CMF_DIR).rglob("*.cmf"))
    assert written == {gen.cmf_path(d, s, c) for d, s, c in CASES}
    assert len(written) == 30


def test_the_model_folder_is_the_package_unchanged() -> None:
    rec = load_source(MODEL)
    assert rec.kind == "model" and rec.model == "gtap6"
    assert set(rec.raw["outputs"]) == {"gtap.tab", "decomp.tab", "init.cmf"}
    assert "to confirm" in rec.raw["notes"]
    assert "GTAP Version 6.2" in (MODEL / "gtap.tab").read_text()


def test_rest_endogenous_is_init_cmfs_closure_on_the_uncondensed_tab() -> None:
    exo, endo, commented = _init_closure()
    variables = _tab_variables()
    # every variable of gtap.tab is placed by init.cmf: exogenous, endogenous,
    # omitted by gtap.sti or backsolved by it
    assert variables == exo | endo | commented
    assert set(gen.OMITTED) <= commented and not set(gen.OMITTED) & (exo | endo)
    text = gen.cmf_text("gtap6_3x3", "tariff", "std")
    lines = _lines(text)
    got = {ln.split("(")[0] for ln in _block(lines, "exogenous")}
    assert got == exo | set(gen.OMITTED)
    assert "rest endogenous;" in lines and "endogenous" not in lines


@pytest.mark.parametrize(("dataset", "shock", "closure"), CASES)
def test_method_files_and_swap(dataset, shock, closure) -> None:
    lines = _lines(gen.cmf_text(dataset, shock, closure))
    assert "method = gragg;" in lines and "steps = 2 4 6;" in lines
    assert "file gtapsets = sets.har;" in lines
    assert "file gtapparm = default.prm;" in lines
    assert "file gtapdata = basedata.har;" in lines
    assert "updated file gtapdata = <cmf>_data.har;" in lines
    assert len([ln for ln in lines if ln.startswith("shock ")]) == 1
    swaps = [ln for ln in lines if ln.startswith("swap ")]
    if closure == "std":
        assert swaps == []
    else:
        assert swaps == ['swap pfactreal("UnSkLab","EU_28") = qo("UnSkLab","EU_28");']
    verbal = [ln for ln in lines if ln.startswith("verbal description")]
    assert len(verbal) == 1 and verbal[0].count(";") == 1


@pytest.mark.parametrize(("dataset", "shock", "closure"), CASES)
def test_every_element_named_exists_in_the_datasets_sets(
    dataset, shock, closure
) -> None:
    sets = read_har(DATA_ROOT / "gtap6" / dataset / "sets.har")
    elems = {
        h: [e.strip() for e in sets[h].array.tolist()] for h in ("H1", "H2", "H6", "H9")
    }
    lines = _lines(gen.cmf_text(dataset, shock, closure))
    named = 0
    for ln in lines:
        if not ln.startswith(("shock ", "swap ")):
            continue
        for var, args in re.findall(r"(\w+)\(([^)]*)\)", ln):
            names = [a.strip() for a in args.split(",")]
            assert all(n.startswith('"') and n.endswith('"') for n in names), ln
            assert len(names) == len(ARG_SETS[var]), ln
            for name, heads in zip(names, ARG_SETS[var], strict=True):
                assert any(name.strip('"') in elems[h] for h in heads), (
                    dataset,
                    ln,
                    name,
                )
                named += 1
    assert named == {"numeraire": 0, "tariff": 3, "prod": 2, "endow": 2,
                     "exptax": 3}[shock] + (4 if closure == "unemp" else 0)  # fmt: skip


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_tariff_and_export_tax_cells_have_a_base_rate(dataset) -> None:
    b = read_har(DATA_ROOT / "gtap6" / dataset / "basedata.har",
                 ["VIMS", "VIWS", "VXWD", "VXMD"])  # fmt: skip
    com, reg, _ = b["VIMS"].set_elements
    i, r, s = gen.CELLS[dataset]["tariff"]
    at = (com.index(i), reg.index(r), reg.index(s))
    tariff = b["VIMS"].array[at] / b["VIWS"].array[at] - 1
    # tms = -10 cuts the power of the tariff by 10 %: the rate stays positive
    assert tariff > 0.10 and (1 + tariff) * 0.9 > 1
    i, r, s = gen.CELLS[dataset]["exptax"]
    at = (com.index(i), reg.index(r), reg.index(s))
    tax = b["VXWD"].array[at] / b["VXMD"].array[at] - 1
    # txs = +2 raises the power of the subsidy (VXMD/VXWD) by 2 %: a smaller tax
    assert tax > 0.02 and 1 / ((1 / (1 + tax)) * 1.02) > 1
    assert np.isfinite(tariff) and np.isfinite(tax)

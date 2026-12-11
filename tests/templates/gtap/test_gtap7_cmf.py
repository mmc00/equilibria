"""The recorded GEMSIM runs of GTAP v7 (``templates/gtap/cmf.py``): which there are and
what each ``run.cmf`` says (parameter file, closure, shock in GEMPACK names)."""

from __future__ import annotations

import pytest

from equilibria.gtap import load
from equilibria.templates.gtap.cmf import experiments, read_cmf, run_dir


@pytest.fixture(scope="module")
def params():
    return load("nus333")


def test_experiments_lists_the_gragg_runs() -> None:
    e = experiments("nus333")
    assert {"tbl45a", "tbl46a", "tbl65b", "me9a"} <= set(e)
    assert e == sorted(e)
    assert experiments("no_such_dataset") == []


def test_read_cmf_tbl46a(params) -> None:
    r = read_cmf(run_dir("nus333", "tbl46a"), params)
    assert r.prm == "esubd0.8.prm"
    assert r.closure.fixed_real_wage == {}
    assert r.shock == {"tms": {("MFG", "ROW", "USA"): 8.6637}}


def test_read_cmf_tbl65b_unemployment(params) -> None:
    r = read_cmf(run_dir("nus333", "tbl65b"), params)  # pebfactreal("Labor","USA")
    assert r.closure.name == "unemp"
    assert r.closure.fixed_real_wage == {"LABOR": ("USA",)}
    assert r.shock == {"to": {("MFG", "MFG", "USA"): -10.9414}}


def test_set_name_and_uniform_spread_over_the_set(params) -> None:
    """TBL64: ``Shock afeall("LABOR",ACTS,"USA") = uniform 10``."""
    r = read_cmf(run_dir("nus333", "tbl64"), params)
    assert r.shock == {
        "afeall": {("LABOR", a, "USA"): 10.0 for a in ("AGR", "MFG", "SER")}
    }


def test_prm_case_follows_the_folder(params) -> None:
    """TBL62B names ``SectorspecificK.prm``; the file is ``sectorspecifick.prm``."""
    assert read_cmf(run_dir("nus333", "tbl62b"), params).prm == "sectorspecifick.prm"


@pytest.mark.parametrize(
    "exp, words",
    [
        ("me9a", ["qgdp(reg) = aoreg(reg)"]),  # a target closure with no name
        ("tbl94", ["qca", "to"]),
        ("altax", ["del_tbal"]),  # another Exogenous list
        ("me7a", ["tpd"]),
    ],
)
def test_runs_the_door_cannot_express_are_refused(params, exp, words) -> None:
    with pytest.raises(NotImplementedError) as e:
        read_cmf(run_dir("nus333", exp), params)
    for w in words:
        assert w in str(e.value), (w, str(e.value))


def test_tbl53_target_was_written_out_by_the_recorder(params) -> None:
    """The Gragg reruns translated ``target% 5 from file tfd.shk`` into numbers."""
    r = read_cmf(run_dir("nus333", "tbl53"), params)
    assert r.shock["tfd"][("AGR", "AGR", "USA")] == 9.32193041


def test_a_target_line_is_refused(params, tmp_path) -> None:
    text = (run_dir("nus333", "tbl46a") / "run.cmf").read_text()
    text += '\nShock tms("AGR","ROW","USA") = target% 5 from file tms.shk;\n'
    (tmp_path / "run.cmf").write_text(text)
    with pytest.raises(NotImplementedError, match="target%"):
        read_cmf(tmp_path, params)

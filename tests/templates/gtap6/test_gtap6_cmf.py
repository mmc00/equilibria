"""The 20 recorded run.cmf files: closure and shock typed by hand from them.

gtap6_20x41 lost its ten GEMSIM runs in MAR-358 (no GEMPACK reference on GTAP 10A);
3x3 and 10x7 keep theirs."""

from __future__ import annotations

import pytest

from equilibria.babel.gempack.cmf import read_cmf, tablo_domains
from equilibria.templates.gtap6.cmf import CORRSENS_SKIP, experiments, load_run, run_cmf
from equilibria.templates.gtap6.data import load_gtap6, tablo

# init.cmf's exogenous list: 36 whole variables, and qo(ENDW_COMM,REG)
WHOLE = [
    "afall",
    "afcom",
    "afeall",
    "afecom",
    "afereg",
    "afesec",
    "afreg",
    "afsec",
    "ams",
    "aoall",
    "aoreg",
    "aosec",
    "atd",
    "atf",
    "atm",
    "ats",
    "au",
    "avareg",
    "avasec",
    "cgdslack",
    "dpgov",
    "dppriv",
    "dpsave",
    "endwslack",
    "incomeslack",
    "pfactwld",
    "pop",
    "profitslack",
    "psaveslack",
    "tm",
    "tms",
    "to",
    "tp",
    "tradslack",
    "tx",
    "txs",
]
SHOCKS = {
    "gtap6_3x3": {
        "endow": ("qo", ("Capital", "EU_28"), 5.0),
        "exptax": ("txs", ("Mnfcs", "ROW", "EU_28"), 2.0),  # GTAP 10A cell
        "numeraire": ("pfactwld", (), 1.0),
        "prod": ("aoall", ("Mnfcs", "USA"), 2.0),
        "tariff": ("tms", ("Food", "EU_28", "ROW"), -10.0),
    },
    "gtap6_10x7": {
        "endow": ("qo", ("Capital", "EU_28"), 5.0),
        "exptax": ("txs", ("Manuf", "IND", "CHN"), 2.0),  # GTAP 10A cell
        "numeraire": ("pfactwld", (), 1.0),
        "prod": ("aoall", ("Manuf", "USA"), 2.0),
        "tariff": ("tms", ("FoodProc", "EU_28", "JPN"), -10.0),
    },
}


def test_tablo_domains() -> None:
    d = tablo_domains(tablo())
    assert len(d) == 243  # Variable statements of gtap.tab
    assert d["qo"] == ("NSAV_COMM", "REG")
    assert d["qfe"] == ("ENDW_COMM", "PROD_COMM", "REG")
    assert d["qtmfsd"] == ("MARG_COMM", "TRAD_COMM", "REG", "REG")
    assert d["pfactwld"] == ()
    assert d["del_taxrgc"] == ("REG",)
    assert d["ev_alt"] == ("REG",)
    assert d["cnttech_afmfdsd"] == ("MARG_COMM", "TRAD_COMM", "REG", "REG")


@pytest.mark.parametrize("dataset", list(SHOCKS))
@pytest.mark.parametrize("closure", ["std", "unemp"])
@pytest.mark.parametrize("shock", ["endow", "exptax", "numeraire", "prod", "tariff"])
def test_run_cmf(dataset: str, closure: str, shock: str) -> None:
    data = load_gtap6(dataset)
    run = load_run(dataset, f"{shock}_{closure}")
    assert run.closure == closure
    var, cell, value = SHOCKS[dataset][shock]
    assert run.shocks == {var: {cell: value}}
    n_reg, n_trad = len(data.reg), len(data.trad)
    want = {("qo", (e, r)) for e in data.endw for r in data.reg}
    if closure == "unemp":
        want = want - {("qo", ("UnSkLab", "EU_28"))}
        want |= {("pfactreal", ("UnSkLab", "EU_28"))}
    qo_like = {c for c in run.exogenous if c[0] in ("qo", "pfactreal")}
    assert qo_like == want
    names = {c[0] for c in run.exogenous}
    assert names == {*WHOLE, "qo"} | ({"pfactreal"} if closure == "unemp" else set())
    # whole variables: every cell (spot checks by hand)
    n_cells = {c[0]: 0 for c in run.exogenous}
    for c in run.exogenous:
        n_cells[c[0]] += 1
    assert n_cells["tms"] == n_trad * n_reg * n_reg
    assert n_cells["pfactwld"] == 1
    assert n_cells["afall"] == n_trad * (n_trad + 1) * n_reg
    assert n_cells["afeall"] == 5 * (n_trad + 1) * n_reg
    assert n_cells["atm"] == n_trad  # atm(m), m over TRAD_COMM in gtap.tab


def test_every_run_is_found() -> None:
    for dataset in SHOCKS:
        assert experiments(dataset) == sorted(
            f"{s}_{c}" for s in SHOCKS[dataset] for c in ("std", "unemp")
        )


def test_swap_backwards_reads_the_same(tmp_path) -> None:  # noqa: ANN001
    """GEMPACK takes ``swap A = B`` in either order (``swap qo(...) =
    pfactreal(...)`` with ``qo`` exogenous reads as the other order)."""
    data = load_gtap6("gtap6_3x3")
    path = run_cmf("gtap6_3x3", "endow_unemp")
    text = path.read_text()
    backwards = text.replace(
        'swap pfactreal("UnSkLab","EU_28") = qo("UnSkLab","EU_28")',
        'swap qo("UnSkLab","EU_28") = pfactreal("UnSkLab","EU_28")',
    )
    assert backwards != text
    p = tmp_path / "backwards.cmf"
    p.write_text(backwards)
    domains = tablo_domains(tablo())
    assert (
        read_cmf(p, data.sets(), domains, skip=CORRSENS_SKIP).exogenous
        == read_cmf(path, data.sets(), domains, skip=CORRSENS_SKIP).exogenous
    )


def test_shock_on_endogenous_cell_raises(tmp_path) -> None:  # noqa: ANN001
    data = load_gtap6("gtap6_3x3")
    text = run_cmf("gtap6_3x3", "endow_std").read_text()
    p = tmp_path / "bad.cmf"
    p.write_text(
        text.replace('shock qo("Capital","EU_28") = 5', 'shock pm("Food","USA") = 5')
    )
    with pytest.raises(ValueError, match="endogenous"):
        read_cmf(p, data.sets(), tablo_domains(tablo()))


@pytest.mark.parametrize(
    ("dataset", "experiment", "folder"),
    [
        ("gtap6_10x7", "tariff_std", "gemsim_tariff_std"),
    ],
)
def test_gemsim_run_picks_the_parity_reference(dataset, experiment, folder) -> None:
    """A run with no ``cmf.REFERENCE_STEPS`` entry compares against its only
    recording."""
    from equilibria.templates.gtap6.cmf import gemsim_run

    assert gemsim_run(dataset, experiment).name == folder


def test_reference_steps_pick_the_finer_recording(monkeypatch) -> None:  # noqa: ANN001
    """A run listed in ``cmf.REFERENCE_STEPS`` asks for the recording at those
    steps (the gtap6_20x41 tariff runs did until MAR-358, when 20x41 lost its
    GEMSIM runs; this planted entry keeps the rule checked)."""
    from equilibria.templates.gtap6 import cmf

    asked: list[dict] = []
    real = cmf.reference

    def fake_reference(dataset, tool, **variant):  # noqa: ANN001, ANN202
        asked.append({"dataset": dataset, "tool": tool, **variant})
        return real(dataset, tool, experiment=variant["experiment"])

    monkeypatch.setattr(cmf, "reference", fake_reference, raising=True)
    monkeypatch.setitem(cmf.REFERENCE_STEPS, ("gtap6_10x7", "tariff_std"), "20-40-60")
    cmf.gemsim_run("gtap6_10x7", "tariff_std")
    cmf.gemsim_run("gtap6_10x7", "prod_std")
    assert asked == [
        {"dataset": "gtap6_10x7", "tool": "gemsim", "experiment": "tariff_std",
         "steps": "20-40-60"},
        {"dataset": "gtap6_10x7", "tool": "gemsim", "experiment": "prod_std"},
    ]  # fmt: skip


@pytest.mark.parametrize("dataset", ["gtap6_3x3", "gtap6_10x7"])
@pytest.mark.parametrize("closure", ["std", "unemp"])
def test_expected_cells_equal_the_recorded_closure(dataset, closure) -> None:  # noqa: ANN001
    """The closure built from its definition is the one every recorded run uses,
    so a base with no recorded runs gets the same closure."""
    from equilibria.templates.gtap6.cmf import closure_cells, expected_cells

    assert expected_cells(closure, load_gtap6(dataset)) == closure_cells(
        dataset, closure
    )


def test_unemp_without_eu28_names_what_is_missing() -> None:
    import dataclasses

    from equilibria.templates.gtap6.cmf import expected_cells

    d = load_gtap6("gtap6_3x3")
    d = dataclasses.replace(d, reg=tuple("XYZ" if r == "EU_28" else r for r in d.reg))
    with pytest.raises(ValueError, match="EU_28"):
        expected_cells("unemp", d)
    assert expected_cells("std", d)  # std needs no particular region


def test_unknown_closure_raises() -> None:
    from equilibria.templates.gtap6.cmf import expected_cells

    with pytest.raises(ValueError, match="free"):
        expected_cells("free", load_gtap6("gtap6_3x3"))  # ty: ignore[invalid-argument-type]

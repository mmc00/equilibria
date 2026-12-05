"""The shared cmf reader: sets a Command file defines with ``xset`` and
``xsubset`` (literal elements and set differences), used in exogenous lists
and shocks. GTAPCOUR's 17 recorded runs need them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.gempack.cmf import read_cmf, tablo_domains
from equilibria.babel.har.reader import read_har
from equilibria.sources import dataset_dir, iter_sources, reference
from equilibria.templates.gtap6.data import load_gtap6

SETS = {
    "REG": ("MOR", "EU", "ROW"),
    "ENDW_COMM": ("Land", "UnSkLab", "SkLab"),
    "TRAD_COMM": ("txt", "wal", "srv"),
}
DOMAINS = {
    "qo": ("ENDW_COMM", "REG"),
    "pfactreal": ("ENDW_COMM", "REG"),
    "tms": ("TRAD_COMM", "REG", "REG"),
    "pop": ("REG",),
}
HEAD = """
xset MOR_REG # Morocco # (MOR);
xsubset MOR_REG is subset of REG;
xset NMOR_REG # Non-Morocco # = REG - MOR_REG;
xset USKL_COMM # unskilled labor # (Unsklab);
xsubset USKL_COMM is subset of ENDW_COMM;
xset NUSK_COMM # other endowments # = ENDW_COMM - USKL_COMM;
xset MNFC_COMM # manufactures # (txt, wal);
xsubset MNFC_COMM is subset of TRAD_COMM;
"""


def _run(tmp_path: Path, text: str):  # noqa: ANN202
    path = tmp_path / "run.cmf"
    path.write_text(text)
    return read_cmf(path, SETS, DOMAINS)


def test_literal_sets_and_differences(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        HEAD
        + """
Exogenous pop qo(ENDW_COMM,NMOR_REG) qo(NUSK_COMM,MOR_REG)
          pfactreal(USKL_COMM,MOR_REG);
Rest Endogenous;
shock pop("MOR") = 1;
""",
    )
    assert run.exogenous == frozenset(
        {("pop", ("MOR",)), ("pop", ("EU",)), ("pop", ("ROW",)),
         ("qo", ("Land", "EU")), ("qo", ("UnSkLab", "EU")), ("qo", ("SkLab", "EU")),
         ("qo", ("Land", "ROW")), ("qo", ("UnSkLab", "ROW")), ("qo", ("SkLab", "ROW")),
         ("qo", ("Land", "MOR")), ("qo", ("SkLab", "MOR")),
         ("pfactreal", ("UnSkLab", "MOR"))}
    )  # fmt: skip
    assert run.sets == {
        "MOR_REG": ("MOR",),
        "NMOR_REG": ("EU", "ROW"),
        "USKL_COMM": ("UnSkLab",),
        "NUSK_COMM": ("Land", "SkLab"),
        "MNFC_COMM": ("txt", "wal"),
    }


def test_uniform_shock_over_a_defined_set(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        HEAD
        + """
Exogenous tms;
Rest Endogenous;
shock tms(MNFC_COMM,"EU","MOR") = uniform -10;
""",
    )
    assert run.shocks == {"tms": {("txt", "EU", "MOR"): -10.0,
                                  ("wal", "EU", "MOR"): -10.0}}  # fmt: skip


def test_a_set_that_is_not_a_subset_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a subset of ENDW_COMM"):
        _run(tmp_path, "xset BAD (MOR); xsubset BAD is subset of ENDW_COMM;")


def test_an_unknown_element_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no element 'xyz'"):
        _run(tmp_path, "xset BAD (xyz);")


def test_a_difference_of_an_unknown_set_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown set NOPE"):
        _run(tmp_path, "xset BAD = REG - NOPE;")


def test_redefining_a_set_differently_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="REG is already a set"):
        _run(tmp_path, "xset REG (MOR, EU);")


def test_a_cmf_without_xset_has_no_sets(tmp_path: Path) -> None:
    run = _run(tmp_path, "Exogenous pop; Rest Endogenous;")
    assert run.sets == {}


# ---- GTAPCOUR's 17 recorded runs (data/gtapcour/gtapcour_shocks)

DS = "gtapcour_28x3"
TAB = Path("data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab")


def _gtapcour_sets() -> dict[str, tuple[str, ...]]:
    """The data's sets plus the TABLO's data-defined ones: OLIG_COMM is
    ``OLIG(i) > 0``, NOLI_SECT = TRAD_COMM - OLIG_COMM + CGDS_COMM."""
    sets = dict(load_gtap6(DS).sets())
    olig = np.asarray(
        read_har(dataset_dir(DS) / "default.prm", select_headers=["OLIG"])["OLIG"].array
    )
    trad = sets["TRAD_COMM"]
    sets["OLIG_COMM"] = tuple(i for i, o in zip(trad, olig, strict=True) if o > 0)
    sets["NOLI_SECT"] = tuple(
        j for j in sets["PROD_COMM"] if j not in sets["OLIG_COMM"]
    )
    return sets


def _experiments() -> list[str]:
    return sorted(
        str(r.variant["experiment"])
        for r in iter_sources()
        if r.kind == "result" and r.dataset == DS and r.tool == "gemsim"
    )


def test_gtapcour_has_17_runs() -> None:
    assert len(_experiments()) == 17


@pytest.mark.parametrize("experiment", _experiments())
def test_every_gtapcour_run_reads(experiment: str) -> None:
    sets = _gtapcour_sets()
    run = read_cmf(
        reference(DS, "gemsim", experiment=experiment) / "run.cmf",
        sets,
        tablo_domains(TAB),
    )
    # typed from the cmf: 34 whole variables + oscale, aoall(NOLI_SECT,REG),
    # qo(...), mkupslack, firms or entryslack, tp or del_ttaxr
    assert len(run.names) == 34 + 6 + (2 if "un" in experiment[-4:-2] else 0)
    assert run.sets["NMOR_REG"] == ("EU", "ROW")
    assert run.sets["NUSK_COMM"] == ("Land", "SkLab", "Capital", "NatRes")
    assert run.shocks


def test_gtapcour_fta_shock_cells() -> None:
    run = read_cmf(
        reference(DS, "gemsim", experiment="ftenfenr") / "run.cmf",
        _gtapcour_sets(),
        tablo_domains(TAB),
    )
    tms = run.shocks["tms"]
    assert len(tms) == 15
    assert tms[("mtp", "EU", "MOR")] == -38.79
    assert all(r == "EU" and s == "MOR" for _, r, s in tms)


def test_gtapcour_unemployment_closure_cells() -> None:
    run = read_cmf(
        reference(DS, "gemsim", experiment="ftneuntr") / "run.cmf",
        _gtapcour_sets(),
        tablo_domains(TAB),
    )
    exo = run.exogenous
    assert ("pfactreal", ("UnSkLab", "MOR")) in exo
    assert ("qo", ("UnSkLab", "MOR")) not in exo
    assert ("qo", ("SkLab", "MOR")) in exo
    assert ("qo", ("UnSkLab", "EU")) in exo
    assert ("del_ttaxr", ("MOR",)) in exo
    assert ("tp", ("MOR",)) not in exo
    assert ("firms", ("txt", "MOR")) in exo
    assert ("aoall", ("txt", "MOR")) not in exo
    assert ("aoall", ("CGDS", "MOR")) in exo

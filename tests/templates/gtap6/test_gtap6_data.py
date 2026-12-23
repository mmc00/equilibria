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
    assert d.cgds == ("CGDS",)  # GTAPAgg2 writes it upper case (GTAP 10A)
    assert d.endw == ("Land", "UnSkLab", "SkLab", "Capital", "NatRes")
    assert d.endws == ("Land", "NatRes")
    assert d.endwm == ("UnSkLab", "SkLab", "Capital")
    assert d.endwc == ("Capital",)  # the TABLO's "(capital)", any case
    assert d.prod == ("Food", "Mnfcs", "Svces", "CGDS")
    assert d.demd == ("Land", "UnSkLab", "SkLab", "Capital", "NatRes",
                      "Food", "Mnfcs", "Svces")  # fmt: skip
    assert d.nsav == (*d.demd, "CGDS")


def test_3x3_values() -> None:
    d = load_gtap6("gtap6_3x3")
    assert d.vdfm.dtype == np.float64
    assert d.vdfm.shape == (3, 4, 3)
    assert d.vfm.shape == (5, 4, 3)
    assert d.vtwr.shape == (1, 3, 3, 3)
    assert d.vdfm[0, 0, 0] == pytest.approx(401338.6875)
    assert d.vims[0, 1, 0] == pytest.approx(23881.623046875, rel=1e-7)
    assert d.save[0] == pytest.approx(635141.0, rel=1e-7)
    np.testing.assert_array_equal(d.dparsum, [1.0, 1.0, 1.0])
    assert int((d.vfm == 0).sum()) == 24
    assert int((d.vtwr == 0).sum()) == 11


def test_3x3_parameters() -> None:
    d = load_gtap6("gtap6_3x3")
    np.testing.assert_array_equal(d.slug, [1, 0, 0, 0, 1])
    np.testing.assert_allclose(d.etrae, [-1.0, 0, 0, 0, -0.001], rtol=1e-7)
    np.testing.assert_array_equal(d.esubt, [0, 0, 0, 0])
    assert d.esubva[3] == 1.0  # cgds
    assert d.esubd[0] == pytest.approx(2.4580843448638916, rel=1e-7)
    np.testing.assert_array_equal(d.rorflex, [10, 10, 10])
    assert d.rordelta == 1
    assert d.incpar[0, 0] == pytest.approx(0.4385642409324646, rel=1e-6)
    assert d.subpar[0, 0] == pytest.approx(0.27786096930503845, rel=1e-7)


def test_10x7() -> None:
    d = load_gtap6("gtap6_10x7")
    assert d.reg == ("USA", "EU_28", "CHN", "JPN", "IND", "SSA", "ROW")
    assert len(d.trad) == 10 and d.marg == ("Svces",)
    assert d.vdfm.shape == (10, 11, 7)
    assert d.vdfm[0, 0, 0] == pytest.approx(292.28851, rel=1e-7)
    assert int((d.vfm == 0).sum()) == 133
    assert int((d.vtwr == 0).sum()) == 86
    assert d.incpar[0, 0] == pytest.approx(1e-6)


def test_datasets() -> None:
    assert DATASETS == ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")


@pytest.mark.parametrize(
    ("dataset", "broken", "worst", "cell"),
    [
        ("gtap6_3x3", 0, 8.39e-8, ("Food", "ROW", "EU_28")),
        ("gtap6_10x7", 0, -1.94e-6, ("Livestock", "USA", "SSA")),
        ("gtap6_20x41", 4, 1.99e-5, ("Fishing", "PRY", "EU_28")),
    ],
)
def test_viws_identity_in_the_data(
    dataset: str, broken: int, worst: float, cell: tuple[str, str, str]
) -> None:
    """basedata.har's VIWS against the TABLO identity VIWS = VXWD + sum_m VTWR
    (the levels model enforces it). gtap6_20x41's data (GTAP 10A, MAR-358) break
    it by more than the values tolerance (1e-5) in 4 cells, the cells parity
    Exception 2 compares against GEMSIM's updated identity (61 on the GTAP 11
    base; 20x41 has no GEMSIM run on GTAP 10A). If the data are fixed, this
    fails: drop the exception with it."""
    from equilibria.templates.gtap6.parity import TOL_VALUES, value_identity_cells

    d = load_gtap6(dataset)
    live = d.viws != 0
    rel = np.where(
        live, (d.vxwd + d.vtwr.sum(axis=0) - d.viws) / np.where(live, d.viws, 1), 0
    )
    k = np.unravel_index(int(np.argmax(np.abs(rel))), rel.shape)
    assert (d.trad[k[0]], d.reg[k[1]], d.reg[k[2]]) == cell
    assert rel[k] == pytest.approx(worst, rel=1e-2)
    assert int((np.abs(rel) > 1e-5).sum()) == broken
    assert TOL_VALUES == 1e-5
    assert int(value_identity_cells(d).sum()) == broken


_BASE_FILES = ("basedata.har", "baserate.har", "sets.har", "default.prm")


def _copy_base(dataset: str, folder):  # noqa: ANN001, ANN202
    import shutil

    from equilibria.sources import dataset_dir

    for f in _BASE_FILES:
        shutil.copy(dataset_dir(dataset) / f, folder / f)
    return folder


def test_load_from_a_folder_equals_load_by_name(tmp_path) -> None:  # noqa: ANN001
    a, b = load_gtap6("gtap6_3x3"), load_gtap6(_copy_base("gtap6_3x3", tmp_path))
    assert a.reg == b.reg and a.trad == b.trad and a.endw == b.endw
    assert np.array_equal(a.vdfm, b.vdfm) and np.array_equal(a.esubm, b.esubm)
    assert b.folder == tmp_path and b.dataset == tmp_path.name


def test_missing_file_names_folder_and_file(tmp_path) -> None:  # noqa: ANN001
    with pytest.raises(FileNotFoundError, match=r"has no basedata\.har"):
        load_gtap6(tmp_path)


def test_unknown_source_names_the_three_places() -> None:
    with pytest.raises(FileNotFoundError, match="not a bundled base"):
        load_gtap6("no_such_gtap6_base")


def test_template_from_a_folder_builds_the_same_model(tmp_path) -> None:  # noqa: ANN001
    from equilibria.templates.gtap6.template import Gtap6, count_free_and_rows

    folder = _copy_base("gtap6_3x3", tmp_path)
    by_name = count_free_and_rows(Gtap6(dataset="gtap6_3x3").period_model())
    assert count_free_and_rows(Gtap6(dataset=folder).period_model()) == by_name
    assert (
        count_free_and_rows(Gtap6(dataset=load_gtap6(folder)).period_model()) == by_name
    )


def test_edited_data_is_an_error_not_a_silent_reload() -> None:
    """The template reads its base from the folder: a Gtap6Data edited in memory
    would be replaced by the files, so it is an error."""
    import dataclasses

    from equilibria.templates.gtap6.template import Gtap6

    d = load_gtap6("gtap6_3x3")
    assert Gtap6(dataset=d).data() is d  # the loaded object itself is fine
    with pytest.raises(ValueError, match="folder"):
        Gtap6(dataset=dataclasses.replace(d, esubm=d.esubm * 2))


def test_a_relative_folder_is_cached_by_its_resolved_path(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _copy_base("gtap6_3x3", a / "base" if (a / "base").mkdir() is None else a)
    _copy_base("gtap6_10x7", b / "base" if (b / "base").mkdir() is None else b)
    monkeypatch.chdir(a)
    first = load_gtap6("base")
    monkeypatch.chdir(b)
    assert load_gtap6("base").reg != first.reg  # not the other folder's cache

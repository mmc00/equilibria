"""GTAPCOUR's data and closure without the repository: a base from the wheel,
data/ or any folder, and the unemployment closures guarded."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest

from equilibria.sources import dataset_dir
from equilibria.templates.gtap6.template import count_free_and_rows
from equilibria.templates.gtapcour.cmf import expected_cells
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.template import Gtapcour

DS = "gtapcour_28x3"


def _copy_base(folder: Path) -> Path:
    for f in ("basedata.har", "baserate.har", "sets.har", "default.prm"):
        shutil.copy(dataset_dir(DS) / f, folder / f)
    return folder


def test_load_from_a_folder_equals_load_by_name(tmp_path: Path) -> None:
    a, b = load_gtapcour(DS), load_gtapcour(_copy_base(tmp_path))
    assert a.olig == b.olig and a.base.reg == b.base.reg
    assert np.array_equal(a.cvr, b.cvr) and np.array_equal(a.base.vdfm, b.base.vdfm)
    assert b.base.folder == tmp_path.resolve()


def test_missing_file_names_folder_and_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"has no basedata\.har"):
        load_gtapcour(tmp_path)


def test_template_from_a_folder_builds_the_same_model(tmp_path: Path) -> None:
    by_name = count_free_and_rows(Gtapcour(dataset=DS).period_model())
    folder = _copy_base(tmp_path)
    assert count_free_and_rows(Gtapcour(dataset=folder).period_model()) == by_name


@pytest.mark.parametrize("closure", ["enuntr", "neuntr"])
def test_unemployment_without_mor_names_what_is_missing(closure: str) -> None:
    d = load_gtapcour(DS)
    base = dataclasses.replace(
        d.base, reg=tuple("XYZ" if r == "MOR" else r for r in d.base.reg)
    )
    moved = dataclasses.replace(d, base=base)
    with pytest.raises(ValueError, match="MOR"):
        expected_cells(closure, moved)  # ty: ignore[invalid-argument-type]
    assert expected_cells("enfenr", moved)  # full employment needs no region

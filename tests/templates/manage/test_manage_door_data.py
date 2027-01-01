"""The pieces of the manage door that need no solve: ``load_manage`` (bundled,
a .gdx file or a folder), ``MANAGEClosureConfig`` (the baseline, and the cells
a shock holds) and ``MANAGE`` taking both."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import load_manage
from equilibria.templates.manage.shocks import SHOCKS, hold_cells
from equilibria.templates.manage.template import MANAGE


def test_load_by_name_folder_and_file_are_the_same_data() -> None:
    a = load_manage("gha_gtap9")
    assert a.path is not None and a.path.name == "GHA_BaU.gdx"
    assert load_manage(a.path.parent).base == a.base
    assert load_manage(a.path).base == a.base


@pytest.mark.parametrize("name", ["gha_gtap9_years", "gha_gtap9_vintages", "cri_gtap9"])
def test_the_base_to_2030_is_bundled(name: str) -> None:
    years = load_manage(name).years
    assert years == tuple(str(y) for y in range(2014, 2031))


def test_missing_gdx_names_folder_and_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"GHA_BaU\.gdx"):
        load_manage(tmp_path)


def test_unknown_name_lists_the_bundled_bases() -> None:
    with pytest.raises(FileNotFoundError, match="gha_gtap9"):
        load_manage("no_such_run")


def test_baseline_holds_nothing() -> None:
    c = MANAGEClosureConfig.baseline()
    assert c.closure == "baseline" and c.hold == ()


def test_holding_is_hold_cells() -> None:
    data, s = load_manage(), SHOCKS["gov_spending"]
    held = MANAGEClosureConfig.baseline().holding(s, data)
    assert held.hold == hold_cells(s, data) != ()


@pytest.mark.parametrize("change", [{"capital_mobility": "fixed"}, {"closure": "free"}])
def test_a_field_the_template_would_ignore_is_rejected(change: dict) -> None:
    with pytest.raises(ValidationError):
        MANAGEClosureConfig.baseline(**change)


def test_template_takes_data_and_closure() -> None:
    data, s = load_manage(), SHOCKS["gov_spending"]
    c = MANAGEClosureConfig.baseline().holding(s, data)
    t = MANAGE(dataset=data, closure=c)
    assert data.path is not None and Path(t.bau_path) == data.path
    old = MANAGE(bau_path=data.path, hold=hold_cells(s, data))
    assert t.data().fixed == old.data().fixed


def test_hold_and_a_holding_closure_together_are_rejected() -> None:
    data, s = load_manage(), SHOCKS["gov_spending"]
    with pytest.raises(ValueError, match="hold"):
        MANAGE(
            dataset=data,
            closure=MANAGEClosureConfig.baseline().holding(s, data),
            hold=hold_cells(s, data),
        )

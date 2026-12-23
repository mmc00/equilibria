"""``equilibria.gtap.shock``: a shock in GEMPACK names, checked before any build."""

from __future__ import annotations

import pytest

from equilibria.gtap import ClosureConfig, load
from equilibria.gtap._shock import shock


@pytest.fixture(scope="module")
def params():
    return load("nus333")


C = ClosureConfig.gtap_default()


def test_tms_cell(params) -> None:
    assert shock({"tms": {("MFG", "ROW", "USA"): 8.6637}}, params, C) == {
        "imptx": {("ROW", "MFG", "USA"): 8.6637}
    }


def test_case_of_names_and_labels(params) -> None:
    assert shock({"QE": {("labor", "usa"): 2.0}}, params, C) == {
        "aft": {("USA", "LABOR"): 2.0}
    }


def test_one_index_plain_string(params) -> None:
    assert shock({"pop": {"USA": 1.0}}, params, C) == {"pop": {("USA",): 1.0}}


def test_spreading_name_keeps_only_routes_with_a_flow(params) -> None:
    """``atd(USA)`` reaches every margin route into USA; nus333 only ships SER margins
    on ROW's AGR and MFG exports to USA (VTWR > 0)."""
    assert shock({"atd": {"USA": 10.0}}, params, C) == {
        "lambdamg": {
            ("SER", "ROW", "AGR", "USA"): 10.0,
            ("SER", "ROW", "MFG", "USA"): 10.0,
        }
    }


def test_two_names_on_one_cell_compound(params) -> None:
    """``tm`` and ``tms`` are both % of the same power: (1.1)(1.2) - 1 = 32 %."""
    out = shock(
        {"tm": {("MFG", "USA"): 10.0}, "tms": {("MFG", "ROW", "USA"): 20.0}}, params, C
    )
    assert out["imptx"][("ROW", "MFG", "USA")] == pytest.approx(32.0, rel=1e-12)


@pytest.mark.parametrize(
    "bad, words",
    [
        ({"tmz": {("MFG", "ROW", "USA"): 1.0}}, ["tmz"]),
        ({"tms": {("XXX", "ROW", "USA"): 1.0}}, ["XXX", "COMM"]),
        ({"tms": {("MFG", "ROW"): 1.0}}, ["tms(MFG,ROW)", "COMM, REG, REG"]),
        ({"au": {("USA",): 1.0}}, ["au", "not a shockable instrument"]),
        ({"atm": {"AGR": 1.0}}, ["atm(AGR)", "no cell"]),  # AGR ships no margin
    ],
)
def test_errors_name_the_problem(params, bad, words) -> None:
    with pytest.raises(ValueError) as e:
        shock(bad, params, C)
    for w in words:
        assert w in str(e.value), (w, str(e.value))


def test_zero_cells_are_dropped_as_gempack_does(params) -> None:
    """A 0 % cell is a no-op in GEMPACK; apply_shock would refuse it mid-run."""
    out = shock(
        {"tms": {("MFG", "ROW", "USA"): 5.0}, "tfe": {("LAND", "MFG", "USA"): 0.0}},
        params,
        C,
    )
    assert out == {"imptx": {("ROW", "MFG", "USA"): 5.0}}


def test_two_names_that_cancel_leave_no_cell(params) -> None:
    out = shock(
        {
            "tm": {("MFG", "USA"): 10.0},
            "tms": {("MFG", "ROW", "USA"): -100 / 11, ("AGR", "ROW", "USA"): 1.0},
        },
        params,
        C,
    )
    assert ("ROW", "MFG", "USA") not in out["imptx"]


def test_a_shock_with_no_change_left_is_refused(params) -> None:
    """An empty shock would make the exercise apply its default +10 % tariff."""
    with pytest.raises(ValueError, match="no cell changes"):
        shock({"tms": {("MFG", "ROW", "USA"): 0.0}}, params, C)


def test_one_name_twice_on_a_cell_is_refused(params) -> None:
    with pytest.raises(ValueError, match=r"tms.*twice"):
        shock(
            {
                "TMS": {("mfg", "usa", "row"): 10.0},
                "tms": {("MFG", "USA", "ROW"): 10.0},
            },
            params,
            C,
        )

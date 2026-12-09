"""results() and shock() of the gtapcour door: the parity harness's numbers by
default, and a shock check that follows the closure."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.core.exercise import Exercise
from equilibria.gtapcour._results import GtapcourResults, results, shock
from equilibria.templates.gtap6.recipe import newton_family_relative
from equilibria.templates.gtap6.reports import percent
from equilibria.templates.gtapcour.closure import GtapcourClosureConfig
from equilibria.templates.gtapcour.cmf import load_run
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.parity import richardson_run
from equilibria.templates.gtapcour.template import Gtapcour, gtapcour_path, levels_shock

DS, RUN = "gtapcour_28x3", "endow_enfenr"


@pytest.fixture(scope="module")
def solved() -> Exercise:
    """On JAX (the family backend), to keep CI time down; Pyomo and JAX agree
    within 1e-9 (tests/family/test_gtapcour_family.py)."""
    pytest.importorskip("jax")
    run = load_run(DS, RUN)
    ex = Exercise(
        Gtapcour(dataset=DS, closure=run.closure, backend="family"),
        gtapcour_path(steps=4, solver=newton_family_relative()),
        shock=levels_shock(run.shocks),
    )
    ex.run()
    return ex


@pytest.mark.needs_asl
@pytest.mark.needs_mumps
def test_default_equals_the_parity_harness(solved: Exercise) -> None:
    r = results(solved)
    assert isinstance(r, GtapcourResults)
    ref, _, _ = richardson_run(DS, RUN, steps=(4, 8), backend="family")
    for name in ("qo", "pm", "qxs", "EV", "firms"):
        kind, raw = ref[name]
        want = np.asarray(percent(kind, np.asarray(raw))).ravel()
        got = r.tables[name].iloc[:, 0].to_numpy()
        # EV is a level (US$ million, up to ~450): two solves of the same run
        # differ by up to 3e-8 (about 1e-9 relative); the percent tables by 1e-12.
        rtol = 1e-8 if name == "EV" else 1e-9
        np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-9, err_msg=name)
    assert list(r.summary.index) == ["MOR", "EU", "ROW"]
    assert list(r.tables["firms"].index.names) == ["OLIG_COMM", "REG"]


def test_firms_and_entry_follow_the_closure() -> None:
    """With entry (en...) the number of firms is endogenous and entryslack is
    fixed; with a fixed number of firms (ne...) it is the other way round."""
    d = load_gtapcour(DS)
    cell: dict[tuple[str, ...], float] = {(d.olig[0], "MOR"): 1.0}
    assert shock({"firms": cell}, d, "nefenr") == levels_shock({"firms": cell})
    with pytest.raises(ValueError, match=r"firms\(.*enfenr"):
        shock({"firms": cell}, d, GtapcourClosureConfig.enfenr())
    assert shock({"entryslack": cell}, d, "enfenr") == levels_shock(
        {"entryslack": cell}
    )


def test_names_and_labels_are_checked() -> None:
    d = load_gtapcour(DS)
    with pytest.raises(ValueError, match="tmz"):
        shock({"tmz": {("x",): 1.0}}, d, "enfenr")
    with pytest.raises(ValueError, match="'XYZ'.*REG"):
        shock({"pop": {"XYZ": 1.0}}, d, "enfenr")
    assert shock({"POP": {"MOR": 1.0}}, d, "enfenr") == levels_shock(
        {"pop": {("MOR",): 1.0}}
    )


@pytest.mark.parametrize(
    "gempack",
    [
        {"oscale": {("mtp", "MOR"): 1.0}},
        {"aoreg": {"MOR": 1.0}},
    ],
)
def test_a_shock_the_levels_rows_refuse_is_refused_up_front(gempack) -> None:  # noqa: ANN001
    """OSCALE, MKUPSLACK and the output shifters that reach an oligopoly cell
    are refused by shock(), before any build or solve."""
    with pytest.raises(ValueError, match="shock on"):
        shock(gempack, load_gtapcour(DS), "enfenr")


def test_edited_data_is_an_error_not_a_silent_reload() -> None:
    import dataclasses

    d = load_gtapcour(DS)
    assert Gtapcour(dataset=d).cournot_data() is d
    with pytest.raises(ValueError, match="folder"):
        Gtapcour(dataset=dataclasses.replace(d, cvr=d.cvr * 2))

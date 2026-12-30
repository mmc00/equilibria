"""check_steps() of the manage door: the same exercise with shorter steps."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pytest

from equilibria.core.exercise import Exercise
from equilibria.manage import check_steps, manage_one_year, manage_shock_year, shock
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.continuation import BackendStrategy, Continuation
from equilibria.templates.manage.data import load_manage
from equilibria.templates.manage.shocks import SHOCKS
from equilibria.templates.manage.template import MANAGE


@dataclass(frozen=True)
class OtherPoint:
    """Solves as ``of``, then leaves one output 1 % off: a run whose result depends
    on the steps, since ``finer`` is the honest strategy."""

    of: Any

    def __call__(self, model: Any, solver: Any) -> str:
        status = self.of(model, solver)
        xp = model.value("xp", ("a-pdr",), "2015")
        model.set_values("xp", "2015", {("a-pdr",): 1.01 * xp})
        return status

    def finer(self, times: int) -> Any:
        return self.of.finer(times)


def _vat(backend: Any, strategy: Any = None) -> Exercise:
    data, s = load_manage(), SHOCKS["vat_up"]
    c = MANAGEClosureConfig.baseline().holding(s, data)
    return Exercise(
        MANAGE(dataset=data, closure=c, backend=backend),
        manage_shock_year(steps=s.steps, strategy=strategy),
        shock=shock(s, data, c),
    )


BACKENDS = [pytest.param("pyomo", marks=pytest.mark.needs_ipopt), "family"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_point_is_an_empty_table(backend: str) -> None:
    if backend == "family":
        pytest.importorskip("jax")
    ex = _vat(backend)
    ex.run()
    assert check_steps(ex).empty


@pytest.mark.parametrize("backend", BACKENDS)
def test_another_point_lists_its_cells(backend: str, caplog: Any) -> None:
    if backend == "family":
        pytest.importorskip("jax")
    off = _vat(backend, OtherPoint(BackendStrategy(1)))
    off.run()
    with caplog.at_level(logging.WARNING):
        moved = check_steps(off)
    assert list(moved["variable"]) == ["xp"]
    assert moved.loc[0, "cell"] == "a-pdr" and moved.loc[0, "year"] == "2015"
    assert moved.loc[0, "gap"] == pytest.approx(0.01 / 1.01, rel=1e-3)
    assert "more than one point" in caplog.text


def test_finer_shortens_every_step() -> None:
    assert Continuation(2, 10).finer(3) == Continuation(6, 30)
    assert BackendStrategy(3).finer(2).finer(2) == BackendStrategy(3, times=4)


def test_nothing_to_check_is_an_error(monkeypatch: Any) -> None:
    ex = Exercise(MANAGE(), manage_one_year())
    with pytest.raises(RuntimeError, match=r"ex\.run\(\)"):
        check_steps(ex)
    with pytest.raises(ValueError, match="at least 2"):
        check_steps(ex, times=1)
    # a solved baseline on Pyomo: one solve, no steps
    monkeypatch.setattr(ex, "codes", {"2015": {"code": "optimal"}})
    with pytest.raises(ValueError, match="family"):
        check_steps(ex)
    # a strategy with no finer()
    ex.recipe = manage_shock_year(strategy=lambda model, solver: solver(model))
    with pytest.raises(ValueError, match="finer"):
        check_steps(ex)

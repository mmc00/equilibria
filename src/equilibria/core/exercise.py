"""The exercise (ADR-0011): one run of a template under a recipe.

An exercise carries its shock and its ``@overwrite`` blocks; nothing is
registered globally, so nothing leaks into the next exercise (#214). Each run
asks the template for a fresh model, never a shared one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from equilibria.core import camera as _camera
from equilibria.core import time_cap
from equilibria.core.driver import NOT_SOLVED, fly
from equilibria.core.period_model import PeriodModel
from equilibria.core.recipe import Recipe


class Template(Protocol):
    def build(
        self, periods: Sequence[str], overwrite: Sequence[Any] = ()
    ) -> PeriodModel:
        """A fresh model with ``periods``, never shared with another call."""
        ...

    def default_recipe(self) -> Recipe: ...


class Exercise:
    """``Exercise(template, recipe, shock, overwrite).run()``."""

    def __init__(
        self,
        template: Template,
        recipe: Recipe | None = None,
        shock: Mapping[str, Any] | None = None,
        overwrite: Sequence[Any] = (),
        camera: _camera.Camera | None = None,
    ) -> None:
        self.template = template
        # core.camera.Camera shot over the build and the run (MAR-218)
        self.camera = camera
        self.recipe = recipe or template.default_recipe()
        self.shock = dict(shock or {})
        self.overwrite = tuple(overwrite)
        if self.shock and not self.recipe.has_kind("shock"):
            raise ValueError(
                f"a shock was given but the recipe has no shock period "
                f"(periods: {', '.join(self.recipe.names)})"
            )
        self.model: PeriodModel | None = None
        # the last run's {period: {"code", "residual"}}; None until a run finishes
        self.codes: dict[str, dict[str, Any]] | None = None

    def run(self) -> dict[str, dict[str, Any]]:
        """Build a fresh model and fly the recipe on it; returns
        ``{period: {"code", "residual"}}``. The model stays on ``self.model``.

        A template may define ``run_scope()``, a context manager entered after
        the build and held over every period (GTAP freezes its built model for
        the garbage collector there, once per run). The codes stay on
        ``self.codes`` once the run finishes (``None`` while it runs or if it raised).
        A template may also define ``closure_scope()``, held over build and run: GTAP
        registers there the hooks of a named closure (``ClosureConfig.unemp``).

        On the Pyomo backend the run, build included, stops with
        ``PyomoTimeCapExceeded`` past the time cap (3 minutes, ADR-0014).

        ``camera`` is held over the build and the run: GTAP's settle runs inside
        the build and is photographed too."""
        self.codes = None
        closure_scope = getattr(self.template, "closure_scope", None)
        with (
            _camera.active(self.camera),
            # one run for the camera: a fly inside the build (GTAP's settle) is
            # nested, so only this run shoots "final"
            _camera.flying(),
            _time_cap(self.template),
            closure_scope() if closure_scope is not None else contextlib.nullcontext(),
        ):
            model = self.template.build(self.recipe.names, self.overwrite)
            self.model = model
            time_cap.check("the end of the model build")
            scope = getattr(self.template, "run_scope", None)
            with scope() if scope is not None else contextlib.nullcontext():
                codes = fly(
                    model, self.recipe, template=self.template, shock=self.shock
                )
            _camera.shoot("final", model, None)
        self.codes = codes
        return codes

    def require_solved(self) -> None:
        """Raise ``RuntimeError`` unless every period the run solved reached
        ``"optimal"`` (a period with no solver, ``"not solved"``, does not count).

        A period that did not solve keeps the levels its solve left, often the
        starting point, so its % changes read as 0 or as a wrong answer with no
        error (PATH missing on the Pyomo route gave a table of zeros, MAR-341).
        Every door's ``results()`` calls this first; the codes stay on
        ``self.codes`` and the levels on ``self.model`` to look at."""
        if self.codes is None:
            raise RuntimeError("run the exercise first: ex.run()")
        bad = {
            name: c.get("code")
            for name, c in self.codes.items()
            if c.get("code") not in ("optimal", NOT_SOLVED)
        }
        if bad:
            listed = "; ".join(f"{name} ({code})" for name, code in bad.items())
            why = " ".join(self.codes[name].get("why", "") for name in bad).strip()
            raise RuntimeError(
                f"not every period solved, so there are no results: {listed}. "
                f"{why + ' ' if why else ''}"
                "ex.codes has each period's code; the levels the solve left are on ex.model"
            )


def _time_cap(template: Any) -> contextlib.AbstractContextManager[None]:
    """The Pyomo time cap over one run, from the start of the build (ADR-0014):
    a template whose ``backend`` is ``"family"`` (JAX) is never capped; any
    other (``"pyomo"``, or a template with no ``backend``) is."""
    if getattr(template, "backend", "pyomo") == "family":
        return time_cap.exempt()
    name = getattr(template, "name", None) or type(template).__name__
    return time_cap.pyomo_run(f"Exercise.run of {name}")

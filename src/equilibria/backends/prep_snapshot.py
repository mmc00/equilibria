"""The prep snapshot (MAR-218): what a Pyomo template's preparation leaves before
each solve, as one hash per model component.

A run takes the snapshot with no solver. Before each solve the camera records
every component of the Pyomo model:

* Var: per cell, fixed / lb / ub / domain / value
* Param: per cell, its value (an equation body only names the Param)
* Constraint / Expression / Objective: active or not, and its expression with the
  numbers rounded (a recalibrated float must not depend on the platform)
* the model attributes the GTAP driver steps read (``_gtap_mode`` ...)

and, at the end of the run, the same of the final model. A saved snapshot then
says, for any later run, which component changed and before which solve.

How the solves are skipped is the template's: a **seam** (a context manager) that
makes every solve of the run, nested ones included, return success, shooting the
camera point ``"solve"`` with ``name`` and ``params`` when it knows them (GTAP:
``templates/gtap/prep_snapshot_seam.py``). A template with no seam gets
:func:`fake_solver_recipe`, and its shots are taken at ``"prepared"``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from equilibria.core.recipe import KindPlan, Recipe

_FLOAT = re.compile(r"-?\d+\.\d+(?:[eE][-+]?\d+)?|-?\d+[eE][-+]?\d+")
# model attributes the GTAP steps and solver read; None on other templates
_M_ATTRS = ("_gtap_mode", "_residual_region", "_base_calibrated", "_sp_source")


def _num(x: Any) -> str | None:
    return None if x is None else repr(round(float(x), 10))


def _expr(e: Any) -> str:
    """An expression's text with every number rounded to 10 digits."""
    return _FLOAT.sub(lambda mt: f"{float(mt.group()):.10g}", str(e))


def component_hashes(m: Any) -> dict[str, str]:
    """``{"<Kind>:<name>": hash}`` of every component of the Pyomo model ``m``."""
    from pyomo.environ import Constraint, Expression, Objective, Param, Var

    out: dict[str, str] = {}
    for v in m.component_objects(Var, descend_into=True):
        h = hashlib.sha256()
        for idx in sorted(v, key=repr):
            vd = v[idx]
            h.update(
                f"{idx!r}|{vd.fixed}|{_num(vd.lb)}|{_num(vd.ub)}|{vd.domain}|"
                f"{_num(vd.value)}\n".encode()
            )
        out[f"Var:{v.name}"] = h.hexdigest()[:16]
    for prm in m.component_objects(Param, descend_into=True):
        h = hashlib.sha256()
        for idx in sorted(prm, key=repr):
            try:
                h.update(f"{idx!r}|{_num(prm[idx])}\n".encode())
            except (TypeError, ValueError):
                h.update(f"{idx!r}|{prm[idx]!r}\n".encode())
        out[f"Param:{prm.name}"] = h.hexdigest()[:16]
    for kind, ctype in (("Con", Constraint), ("Expr", Expression), ("Obj", Objective)):
        for c in m.component_objects(ctype, descend_into=True):
            h = hashlib.sha256()
            for idx in sorted(c, key=repr):
                cd = c[idx]
                active = getattr(cd, "active", True)
                h.update(f"{idx!r}|{active}".encode())
                if active:
                    if ctype is Constraint:
                        h.update(
                            f"|{_expr(cd.body)}|{_num(cd.lower)}|{_num(cd.upper)}".encode()
                        )
                    else:
                        h.update(f"|{_expr(cd.expr)}".encode())
                h.update(b"\n")
            out[f"{kind}:{c.name}"] = h.hexdigest()[:16]
    for a in _M_ATTRS:
        out[f"Attr:{a}"] = repr(getattr(m, a, None))
    return out


def params_hash(params: Any) -> str:
    """The hash of the parameter object a solver receives (GTAP's staged params)."""
    from equilibria.blocks.gtap.fingerprint import _feed, _Uncoverable

    h = hashlib.sha256()
    try:
        for name, val in sorted(vars(params).items()):
            h.update(name.encode() + b"=")
            _feed(h, val, numeric=False)
    except _Uncoverable as exc:
        return f"uncoverable: {exc}"
    return h.hexdigest()[:16]


class SnapshotCamera:
    """Records the shots of one run (``core.camera.Camera``)."""

    def __init__(self) -> None:
        self._solves: list[dict] = []
        self._prepared: list[dict] = []
        self._final: dict | None = None

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        if point == "solve":
            comps = component_hashes(extra["pyomo"])
            if "params" in extra:
                comps["params"] = params_hash(extra["params"])
            self._solves.append({"call": f"solve:{extra['name']}", "components": comps})
        elif point == "prepared":
            self._prepared.append(
                {"call": f"solve:{period}", "components": component_hashes(model.pyomo)}
            )
        elif point == "final":
            self._final = {"call": "final", "components": component_hashes(model.pyomo)}

    @property
    def shots(self) -> list[dict]:
        """The shots before each solve (the seam's, else the driver's), then the
        final one."""
        return [
            *(self._solves or self._prepared),
            *([self._final] if self._final else []),
        ]


def _succeed(model: Any) -> str:
    record = getattr(model, "record_solve", None)
    if record is not None:
        record({"termination_code": 1, "residual": 0.0})
    return "optimal"


def fake_solver_recipe(recipe: Recipe) -> Recipe:
    """``recipe`` with every solver replaced by one that returns ``"optimal"``
    without touching the model (and records that success where the model keeps
    one); a period with no solver keeps none."""
    plans: dict[str, KindPlan] = {
        kind: dataclasses.replace(plan, solver=_succeed) if plan.solver else plan
        for kind, plan in recipe.plans.items()
    }
    return dataclasses.replace(recipe, plans=plans)


def take(
    template: Any,
    recipe: Recipe,
    *,
    shock: Any = None,
    seam: contextlib.AbstractContextManager[Any] | None = None,
) -> list[dict]:
    """The snapshot of one run of ``template`` with ``recipe``: inside ``seam``
    when given, else with :func:`fake_solver_recipe`."""
    from equilibria.core.exercise import Exercise

    cam = SnapshotCamera()
    fly_recipe = recipe if seam is not None else fake_solver_recipe(recipe)
    with seam if seam is not None else contextlib.nullcontext():
        Exercise(template, fly_recipe, shock=shock, camera=cam).run()
    return cam.shots


def diff(expected: list[dict], got: list[dict]) -> list[str]:
    """Readable differences: a changed call sequence and each changed component."""
    out = []
    if [s["call"] for s in expected] != [s["call"] for s in got]:
        out.append(
            f"call sequence: {[s['call'] for s in expected]} -> "
            f"{[s['call'] for s in got]}"
        )
    for i, (e, g) in enumerate(zip(expected, got, strict=False)):
        ec, gc = e["components"], g["components"]
        for name in sorted(set(ec) | set(gc)):
            if ec.get(name) != gc.get(name):
                out.append(f"#{i} {g['call']}: {name}")
    return out


def load(path: Path) -> dict[str, list[dict]]:
    """A saved snapshot: ``{case: shots}``."""
    return json.loads(Path(path).read_text())


def write(path: Path, cases: dict[str, list[dict]]) -> None:
    Path(path).write_text(json.dumps(cases, sort_keys=True, indent=1) + "\n")

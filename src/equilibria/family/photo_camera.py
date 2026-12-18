"""The photo camera (MAR-218): a run on the core writes the Pyomo photos.

A ``core.camera.Camera`` that writes the layout :mod:`equilibria.family.prep_capture`
reads (``<n>_<tag>_<period>.pkl``, ``<n>_S_<period>.json``, ``final.pkl``,
``settled.pkl``), so the family tests read a retaken photo as they read the
frozen ones. ``n`` counts the ``start`` points of the run: on a GTAP run with
``base_calibrated``, 001/002 are the settle inside the build.

Photos are Pyomo photos: the camera walks the period model's ``.pyomo`` as the
old writer did, every Var and Constraint cell included.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

from equilibria.family.prep_capture import Photo, _rows, _vars, final_photo


def _pyomo(model: Any) -> Any:
    m = getattr(model, "pyomo", None)
    if m is None:
        raise TypeError(
            f"the photo camera needs a Pyomo period model (one with .pyomo), "
            f"got {type(model).__name__}"
        )
    return m


class PhotoCamera:
    """Writes the photos of one run into ``out``."""

    def __init__(self, out: Path) -> None:
        self.out = Path(out)
        self.n = 0
        self.period: str | None = None  # the period of the last squared system

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        if point == "start":
            self.n += 1
            m = _pyomo(model)
            self._write(Photo("A", self.n, str(period), _vars(m, None), _rows(m)))
        elif point == "prepared":
            m = _pyomo(model)
            self._write(Photo("A2", self.n, str(period), _vars(m, None), _rows(m)))
        elif point == "squared":
            self._squared(str(period), **extra)
        elif point == "solve_record":
            self._solve_record(**extra)
        elif point == "settled":
            self._write_named("settled.pkl", extra["settled"])
        elif point == "final":
            self._write_named("final.pkl", final_photo(_pyomo(model), self.n))

    def _squared(
        self,
        period: str,
        *,
        pyomo: Any,
        constraints: list,
        free_variables: list,
        n_deact: int,
        n_fixed: int,
        forced: Any = (),
    ) -> None:
        """Photo B: the squared system PyomoNLP is about to receive. ``forced`` are
        the GAMS pairs handed to the matching as ``(eq, var, hard)``."""
        from pyomo.core.expr.visitor import identify_variables

        self.period = period
        self._write(
            Photo(
                "B",
                self.n,
                period,
                _vars(pyomo, period),
                _rows(pyomo),
                con_names=[c.name for c in constraints],
                var_names=[v.name for v in free_variables],
                incidence=[
                    [v.name for v in identify_variables(c.body, include_fixed=True)]
                    for c in constraints
                ],
                n_deact=int(n_deact),
                n_fixed=int(n_fixed),
                forced=[
                    (str(fp[0]), str(fp[1]), len(fp) > 2 and bool(fp[2]))
                    for fp in forced
                ],
            )
        )

    def _solve_record(
        self,
        *,
        pyomo: Any,
        code: int,
        nit: int,
        nfact: int | None,
        trace: list | None,
        residual: float,
        method: str,
        linsolve: str | None,
        cfg: dict | None,
        null_pivots: list | None,
        converged: bool,
        wall: float,
    ) -> None:
        """Photo P and the stats S of the solve that wrote its solution back."""
        period = str(self.period)
        self._write(Photo("P", self.n, period, _vars(pyomo, period), {}))
        cfg = cfg or {}
        stats = {
            "n": self.n,
            "period": period,
            "code": int(code),
            "converged": bool(converged),
            "nit": int(nit),
            "nfact": nfact,
            "residual": float(residual),
            "method": method,
            "linsolve": linsolve,
            "trace_f_inf": [t[0] for t in trace or []],
            "trace_f_scaled_inf": [t[1] for t in trace or []],
            "tr_env": {
                k: v
                for k, v in sorted(os.environ.items())
                if k.startswith("EQUILIBRIA_GTAP_TR_")
            },
            "mumps_env": {
                k: v
                for k, v in sorted(os.environ.items())
                if k.startswith("EQUILIBRIA_GTAP_MUMPS_") or k == "EQUILIBRIA_GTAP_GMIN"
            },
            "gmin": cfg.get("gmin"),
            "icntl": cfg.get("icntl"),
            "null_pivots": list(null_pivots or []),
            "wall_s": float(wall),
        }
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / f"{self.n:03d}_S_{period}.json").write_text(
            json.dumps(stats, indent=1)
        )

    def _write(self, photo: Photo) -> None:
        self._write_named(f"{photo.n:03d}_{photo.tag}_{photo.period}.pkl", photo)

    def _write_named(self, name: str, obj: Any) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / name).open("wb") as fh:
            pickle.dump(obj, fh, protocol=5)


__all__ = ["PhotoCamera"]

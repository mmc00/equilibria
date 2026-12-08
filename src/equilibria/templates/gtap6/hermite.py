"""The reports of a shock path from a few solved nodes (change
gtapcour-hermite-path).

The model variables at the end of a path do not depend on the path; GEMPACK's
Divisia and ``(linear,change)`` reports do, as integrals along it. A path of
``N`` solved nodes (``check``, ``step_1 ... step_N``, the shock in equal parts
of the path parameter ``t`` from 0 to 1) gives each state's derivative in ``t``
from the nodes (``node_derivatives``), the states between nodes by cubic
Hermite interpolation (``path_state``), and the reports on a dense grid of
those states combined by Romberg (``hermite_results``). The three Divisia
levels solved inside each node (``DivisiaRows``: a trapezoid from the node
before) are integrated again on the filled path first (``divisia_on_path``):
their trapezoid error is small, but the ``(linear,change)`` reports multiply
it by values in millions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from equilibria.templates.gtap6.reports import Result, State, _coefficients

Arr = np.ndarray
# the dense grids of the reports (points per path; Romberg over the three) and
# the points per node interval of the Divisia integral (Romberg over n, n/2, n/4):
# on ftenfenr and ftneuntr at 8 nodes, (16, 32, 64) and 16 move no report by
# more than 4e-8 from (64, 128, 256) and 64, at a quarter of the time
DENSE: tuple[int, int, int] = (16, 32, 64)
DIVISIA_SUB = 16
MIN_INTERVALS = 5  # the one-sided five-point differences need six nodes


def _numeric(x: Any) -> bool:
    return isinstance(x, (float, np.floating)) or (
        isinstance(x, np.ndarray) and x.dtype.kind == "f"
    )


def node_derivatives(states: Sequence[State]) -> list[dict[str, Arr]]:
    """The derivative in ``t`` of every numeric array of the nodes ``states``
    (equally spaced in ``t`` from 0 to 1): five-point central differences,
    one-sided five-point ones at the first two and last two nodes. Raises
    under ``MIN_INTERVALS`` intervals."""
    n = len(states) - 1
    if n < MIN_INTERVALS:
        raise ValueError(f"a Hermite path needs {MIN_INTERVALS} intervals, got {n}")
    h = 1.0 / n
    out: list[dict[str, Arr]] = [{} for _ in states]
    for key, first in states[0].a.items():
        if not _numeric(first):
            continue
        y = np.array([np.asarray(s.a[key], dtype=float) for s in states])
        d = np.empty_like(y)
        d[2:-2] = (-y[4:] + 8 * y[3:-1] - 8 * y[1:-3] + y[:-4]) / (12 * h)
        d[:2] = (-25 * y[:2] + 48 * y[1:3] - 36 * y[2:4] + 16 * y[3:5]
                 - 3 * y[4:6]) / (12 * h)  # fmt: skip
        d[-2:] = (25 * y[-2:] - 48 * y[-3:-1] + 36 * y[-4:-2] - 16 * y[-5:-3]
                  + 3 * y[-6:-4]) / (12 * h)  # fmt: skip
        for j, dj in enumerate(d):
            out[j][key] = dj
    return out


def path_state(states: Sequence[State], derivs: Sequence[dict[str, Arr]],
               t: float, cal: Any) -> State:  # fmt: skip
    """The state at ``t`` in [0, 1]: each numeric array by cubic Hermite
    interpolation between the two nodes around ``t`` (in logs where both
    nodes are positive, so a flow that grows a hundredfold stays smooth), the
    rest from the node before; the coefficients rebuilt
    (``reports._coefficients``)."""
    n = len(states) - 1
    j = min(int(np.floor(t * n)), n - 1)
    h, u = 1.0 / n, t * n - j
    h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
    h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
    a: dict[str, Any] = {}
    for key, v0 in states[j].a.items():
        if key not in derivs[j]:
            a[key] = v0
            continue
        y0 = np.asarray(v0, dtype=float)
        y1 = np.asarray(states[j + 1].a[key], dtype=float)
        d0, d1 = derivs[j][key], derivs[j + 1][key]
        if np.all(y0 > 0) and np.all(y1 > 0):
            v = np.exp(h00 * np.log(y0) + h10 * h * d0 / y0
                       + h01 * np.log(y1) + h11 * h * d1 / y1)  # fmt: skip
        else:
            v = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1
        a[key] = float(v) if np.ndim(v) == 0 else v
    s = State(a)
    _coefficients(s, cal)
    return s


def _romberg(x1: Any, x2: Any, x4: Any) -> Any:
    """Romberg from trapezoids at steps h, 2h, 4h (errors in h^2, h^4)."""
    return (64 * np.asarray(x1) - 20 * np.asarray(x2) + np.asarray(x4)) / 45


def divisia_on_path(states: Sequence[State], derivs: Sequence[dict[str, Arr]],
                    cal: Any, sub: int = DIVISIA_SUB) -> list[State]:  # fmt: skip
    """The nodes with the three in-solve Divisia levels (``DivisiaRows``:
    ``pfactwld``, ``ppriv``, ``psave``; ``pfactreal = PM/PPRIV``) integrated
    again from the first node along the filled path, ``sub`` points an
    interval, Romberg over ``sub``, ``sub/2``, ``sub/4``."""
    if sub % 4:
        raise ValueError(f"sub={sub}: must be a multiple of 4")
    st = cal.sets
    ne, nr = len(st["ENDW"]), len(st["REG"])
    delta = np.asarray(cal.values["delta"], dtype=float)

    def saving_weights(s: State) -> Arr:
        net = s.pcgds * (s.qcgds - delta * s.kb)
        return (net - s.save) / net.sum()

    def step(sa: State, sb: State) -> Arr:
        va, vb = sa.pm[:ne] * sa.qo[:ne], sb.pm[:ne] * sb.qo[:ne]
        wbar = 0.5 * (va / va.sum() + vb / vb.sum())
        fw = (wbar * np.log(sb.pm[:ne] / sa.pm[:ne])).sum()
        pp = (0.5 * (sa.conshr + sb.conshr) * np.log(sb.pp / sa.pp)).sum(axis=0)
        ws = 0.5 * (saving_weights(sa) + saving_weights(sb))
        ps = (ws * np.log(sb.pcgds / sa.pcgds)).sum()
        return np.array([fw, *pp, ps])

    n = len(states) - 1
    total = n * sub
    width = 2 + nr
    acc = {g: np.zeros(width) for g in (1, 2, 4)}
    prev = dict.fromkeys((1, 2, 4), states[0])
    at_nodes = {g: [np.zeros(width)] for g in (1, 2, 4)}
    for i in range(1, total + 1):
        s = path_state(states, derivs, i / total, cal)
        for g in (1, 2, 4):
            if i % g == 0:
                acc[g] = acc[g] + step(prev[g], s)
                prev[g] = s
                if i % sub == 0:
                    at_nodes[g].append(acc[g].copy())
    s0, out = states[0], []
    for k, s in enumerate(states):
        c = _romberg(at_nodes[1][k], at_nodes[2][k], at_nodes[4][k])
        a = dict(s.a)
        a["pfactwld"] = s0.pfactwld * float(np.exp(c[0]))
        a["ppriv"] = s0.ppriv * np.exp(c[1 : 1 + nr])
        own = np.log(s.pcgds / s0.pcgds) + np.log(s.psaveslack / s0.psaveslack)
        a["psave"] = s0.psave * np.exp(own + c[1 + nr])
        a["pfactreal"] = s.pm[:ne] / a["ppriv"][None]
        fixed = State(a)
        _coefficients(fixed, cal)
        out.append(fixed)
    return out


def hermite_results(
    states: Sequence[State],
    cal: Any,
    results: Callable[[Sequence[State], Any], Result],
    dense: tuple[int, int, int] = DENSE,
) -> tuple[Result, list[State]]:
    """Every reported variable of the path through the nodes ``states``:
    ``results`` (the template's reports) on the filled path at the three
    ``dense`` grids, combined by Romberg in raw units, after the Divisia
    levels are integrated again (``divisia_on_path``). Returns the result and
    the corrected nodes (their first and last give the value headers)."""
    lo, mid, hi = dense
    if (mid, hi) != (2 * lo, 4 * lo):
        raise ValueError(f"dense={dense}: give (m, 2m, 4m)")
    derivs = node_derivatives(states)
    nodes = divisia_on_path(states, derivs, cal)
    derivs = node_derivatives(nodes)
    r = {m: results([path_state(nodes, derivs, t, cal)
                     for t in np.linspace(0.0, 1.0, m + 1)], cal)
         for m in dense}  # fmt: skip
    out = Result({name: (kind, _romberg(r[hi][name][1], r[mid][name][1],
                                        r[lo][name][1]))
                  for name, (kind, _) in r[hi].items()})  # fmt: skip
    out.levels.update(r[hi].levels)
    return out, nodes


__all__ = ["DENSE", "divisia_on_path", "hermite_results", "node_derivatives",
           "path_state"]  # fmt: skip

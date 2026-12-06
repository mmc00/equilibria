"""GTAPCOUR's reported variables over a solved path: gtap6's reports
(``gtap6.reports``), the three GTAP 6.1 forms that differ from 6.2, and the
Cournot module's variables.

The 6.1 forms (maintainer, 2026-12-04: gtapcour-only copies, gtap6 untouched):

- ``SX_IR`` of a non-margin good divides by the region's exports without the
  margin sales ``VST`` (6.2 adds them): ``c1_ir``, ``c2_ir``, ``c1_r``,
  ``c2_r`` and ``tot2`` change; ``c3`` and the price indices do not;
- ``CNTalleffir`` is over TRAD (one equation, CONT_EV_alleffir), not DEMD:
  gtap6's commodity part;
- ``CNTdpar`` and the dpar term of ``EV_ALT`` carry a ``+`` sign in 6.1; both
  are 0 in every run (``dppriv``, ``dpgov``, ``dpsave`` are never shocked), as
  gtap6 writes them.

Cournot variables (gtapcour.tab 3938-4195): the levels of the ``Cournot`` and
``PerceivedElasticity`` blocks as log changes (``firms``, ``qof``, ``p_SCALE``,
``p_CDR``, ``p_AC_MARKUP``, ``p_MC_MARKUP``, ``p_ZETA``, ``p_DELAST``,
``entryslack``, ``OSCALE``), ``c_CV_RATIO`` as a change, ``mkupslack`` (always
fixed at 0) as 0, and the value totals ``p_VXMD_L``, ``p_VIMS_L``, ``p_VOM_L``,
``p_VDM_L``, ``p_VIM_L`` and ``voutput`` from the path's end points.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from equilibria.templates.gtap6.reports import Result, State, _share, lnr
from equilibria.templates.gtap6.reports import read_state as read_state_gtap6
from equilibria.templates.gtap6.reports import results as results_gtap6

Arr = np.ndarray
# levels of the Cournot blocks, over (OLIG, REG)
COURNOT: tuple[str, ...] = ("FIRMS", "QOF", "SCALE", "CDR", "CV", "AC_MARKUP",
                            "MC_MARKUP", "ENTRYSLACK", "MKUPSLACK", "OSCALE",
                            "ZETA", "DELAST")  # fmt: skip
# sl4dump name -> the level it is the percent change of
PCT_OF: dict[str, str] = {
    "firms": "FIRMS", "qof": "QOF", "p_SCALE": "SCALE", "p_CDR": "CDR",
    "p_AC_MARKUP": "AC_MARKUP", "p_MC_MARKUP": "MC_MARKUP", "p_ZETA": "ZETA",
    "p_DELAST": "DELAST", "entryslack": "ENTRYSLACK", "OSCALE": "OSCALE",
}  # fmt: skip


def read_state(m: Any, period: str, cal: Any) -> State:
    """gtap6's state of ``period`` plus the Cournot levels (``s.FIRMS``...)."""
    s = read_state_gtap6(m, period, cal)
    olig, reg = cal.sets["OLIG"], cal.sets["REG"]
    for name in COURNOT:
        d = m.values(name, period)
        s.a[name] = np.array([[d[(i, r)] for r in reg] for i in olig])
    return s


def path_states(m: Any, cal: Any) -> list[State]:
    """The solved path of a run: ``check``, then the shock periods in order."""
    names = [p for p in m.periods if p == "check" or p.startswith("step_")]
    return [read_state(m, p, cal) for p in names]


def results(states: Sequence[State], cal: Any) -> Result:
    """Every reported variable of ``gtapcour.tab`` over the path ``states``."""
    out = results_gtap6(states, cal)
    st = cal.sets
    nt, ne = len(st["TRAD"]), len(st["ENDW"])
    s0, sk = states[0], states[-1]
    kind, raw = out["CNTalleffir"]
    out["CNTalleffir"] = (kind, np.asarray(raw)[ne:])  # 6.1: over TRAD
    _tot_decomposition_61(states, cal, out)
    for name, level in PCT_OF.items():
        out[name] = ("pct", lnr(getattr(sk, level), getattr(s0, level)))
    out["mkupslack"] = ("pct", np.zeros_like(s0.MKUPSLACK))
    out["c_CV_RATIO"] = ("chg", sk.CV - s0.CV)
    out.levels["c_CV_RATIO"] = s0.CV
    oi = [st["TRAD"].index(i) for i in st["OLIG"]]

    def lv(name: str, f: Callable[[State], Arr]) -> None:
        out[name] = ("pct", lnr(f(sk), f(s0)))

    pm_t = lambda s: s.pm[ne : ne + nt]  # noqa: E731
    lv("p_VXMD_L", lambda s: (pm_t(s)[:, :, None] * s.qxs)[oi])
    lv("p_VIMS_L", lambda s: (s.pms * s.qxs)[oi])
    lv("p_VOM_L", lambda s: (pm_t(s) * s.qo[ne : ne + nt])[oi])
    lv("p_VDM_L", lambda s: (pm_t(s) * s.qds)[oi])
    lv("p_VIM_L", lambda s: (s.pim * s.qim)[oi])
    lv("voutput", lambda s: s.pm[ne:] * s.qo[ne:])
    return out


def _tot_decomposition_61(states: Sequence[State], cal: Any, out: Result) -> None:
    """gtap6's EXPPRICE ... TOT2eq (``reports._tot_decomposition``) with 6.1's
    ``SX_IR``: a non-margin good's share of the region's exports divides by
    ``sum_k sum_s VXWD(k,r,s)``, without ``VST``. Only ``c1``, ``c2`` and
    ``tot2`` read ``SX_IR``; they are recomputed here, the rest kept."""
    st = cal.sets
    nt, ne = len(st["TRAD"]), len(st["ENDW"])
    mi = [st["TRAD"].index(m) for m in st["MARG"]]
    steps = list(zip(states[:-1], states[1:], strict=True))

    def coef(s: State) -> dict[str, Arr]:
        vxwd, vst = s.vxwd, s.vst
        exp_ir = vxwd.sum(axis=2)
        exp_ir[mi] += vst
        sx_irs = _share(vxwd, exp_ir[:, :, None])
        sxt = np.zeros_like(exp_ir)
        sxt[mi] = _share(vst, exp_ir[mi])
        vticomm = s.vtmfsd.sum(axis=(1, 2))
        viwdirall = vxwd.sum(axis=1)
        viwdirall[mi] += vticomm
        sm_irs = vxwd / viwdirall[:, None, :]
        smt = np.zeros_like(viwdirall)
        smt[mi] = vticomm / viwdirall[mi]
        sx_ir = vxwd.sum(axis=2) / vxwd.sum(axis=(0, 2))[None]  # 6.1, NMRG rows
        sx_ir[mi] = exp_ir[mi] / exp_ir.sum(axis=0)  # margins: with VST, as 6.2
        return {"sx_irs": sx_irs, "sxt": sxt, "sm_irs": sm_irs, "smt": smt,
                "sx_ir": sx_ir, "sm_ir": viwdirall / viwdirall.sum(axis=0),
                "sw_ir": exp_ir / exp_ir.sum(axis=1)[:, None],
                "sw_i": exp_ir.sum(axis=1) / exp_ir.sum()}  # fmt: skip

    def avg(sa: State, sb: State, k: str) -> Arr:
        return 0.5 * (coef(sa)[k] + coef(sb)[k])

    def px_ir(sa: State, sb: State) -> Arr:
        res = (avg(sa, sb, "sx_irs") * lnr(sb.pfob, sa.pfob)).sum(axis=2)
        pmm = lambda s: s.pm[ne : ne + nt]  # noqa: E731
        return res + avg(sa, sb, "sxt") * lnr(pmm(sb), pmm(sa))

    def pm_ir(sa: State, sb: State) -> Arr:
        res = (avg(sa, sb, "sm_irs") * lnr(sb.pfob, sa.pfob)).sum(axis=1)
        res[mi] += avg(sa, sb, "smt")[mi] * lnr(sb.pt, sa.pt)[:, None]
        return res

    def px_i(sa: State, sb: State) -> Arr:
        return (avg(sa, sb, "sw_ir") * px_ir(sa, sb)).sum(axis=1)

    def px_(sa: State, sb: State) -> Arr:
        return (avg(sa, sb, "sw_i") * px_i(sa, sb)).sum()

    def c1(sa: State, sb: State) -> Arr:
        d = px_i(sa, sb) - px_(sa, sb)
        return (avg(sa, sb, "sx_ir") - avg(sa, sb, "sm_ir")) * d[:, None]

    def c2(sa: State, sb: State) -> Arr:
        return avg(sa, sb, "sx_ir") * (px_ir(sa, sb) - px_i(sa, sb)[:, None])

    def c3(sa: State, sb: State) -> Arr:
        return avg(sa, sb, "sm_ir") * (pm_ir(sa, sb) - px_i(sa, sb)[:, None])

    def chain(inc: Callable[[State, State], Arr]) -> Arr:
        return np.asarray(sum(inc(sa, sb) for sa, sb in steps))

    out["c1_ir"] = ("div", chain(c1))
    out["c2_ir"] = ("div", chain(c2))
    out["c1_r"] = ("div", chain(lambda a, b: c1(a, b).sum(axis=0)))
    out["c2_r"] = ("div", chain(lambda a, b: c2(a, b).sum(axis=0)))
    out["tot2"] = ("div", chain(lambda a, b: (c1(a, b) + c2(a, b)
                                             - c3(a, b)).sum(axis=0)))  # fmt: skip

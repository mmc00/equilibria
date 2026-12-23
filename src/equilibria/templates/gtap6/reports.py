"""GTAP 6.2's reported variables over a solved path (design, Decision 2:
every Divisia report and decomposition as a post-step over the same path).

A path is the list of solved periods ``check, step_1, ..., step_K``; each is
read once into a ``State`` of numpy arrays in the TABLO's index order (values
in the HAR's units, ``calibration.SCALE`` undone). Every TABLO variable of
``sl4dump.har`` is then one of:

- ``pct``: a levels variable or an exact levels form (a value total): the log
  change ``100 ln(L_K/L_0)``;
- ``div``: a Divisia index (a value-weighted sum of percent changes over
  Formula weights): the trapezoid sum over the steps of ``wbar 100 dln x``,
  nested indices summed from their parts' increments;
- ``chg``: a ``(change)`` variable with an exact end-point form
  (``del_taxr*``, ``DTBAL*``, ``EV``): ``L_K - L_0``;
- ``lin``: a ``(linear,change)`` variable: the trapezoid sum of its right-hand
  side.

``pct`` and ``div`` results are log changes (x100); ``percent`` turns them into
GEMPACK percentages. Two paths (K and 2K) combine by Richardson in these units.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from equilibria.templates.gtap6.calibration import (
    GOV,
    IMP,
    OUT,
    SCALE,
    TOT,
    VA,
    leaf,
    pair,
)

Arr = np.ndarray


class Result(dict[str, tuple[str, Arr]]):
    """``{var: (kind, raw)}``; ``levels`` holds the check-period level of each
    ``chg`` variable (for a relative gap)."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.levels: dict[str, Arr] = {}


@dataclass
class State:
    """One solved period as TABLO-shaped arrays (``s.pm[i, r]`` over NSAV x
    REG ...) and the coefficients built from them."""

    a: dict[str, Any]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["a"][name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def read_state(m: Any, period: str, cal: Any) -> State:
    """Read ``period`` of the period model ``m`` into a ``State``."""
    st = cal.sets
    reg, trad, marg, endw = st["REG"], st["TRAD"], st["MARG"], st["ENDW"]
    endws, prod, nsav = st["ENDWS"], st["PROD"], st["NSAV"]
    cache: dict[str, dict] = {}

    def vals(name: str) -> dict:
        if name not in cache:
            cache[name] = m.values(name, period)
        return cache[name]

    def grid(name: str, axes: Sequence[Sequence[str]],
             key: Callable[..., tuple] | None = None) -> Arr:  # fmt: skip
        d = vals(name)
        shape = tuple(len(a) for a in axes)
        out = np.empty(shape)
        for idx in np.ndindex(shape):
            names = tuple(ax[k] for ax, k in zip(axes, idx, strict=True))
            out[idx] = d[key(*names) if key else names]
        return out

    def scalar(name: str) -> float:
        return float(next(iter(vals(name).values())))

    a: dict[str, Any] = {}
    u = 1.0 / SCALE  # quantities back to the HAR's units
    a["pm"] = grid("PM", (nsav, reg))
    a["qo"] = grid("QO", (nsav, reg)) * u
    a["ps"] = grid("PS", (nsav, reg))
    a["to"] = grid("TO", (nsav, reg))
    tri = (trad, reg, reg)
    for k in ("pfob", "pcif", "txs", "tms", "ptrans"):
        a[k] = grid(k.upper(), tri)
    a["pms"] = grid("PMS", tri, lambda i, r, s: (r, pair(i, s)))
    a["qxs"] = grid("QXS", tri, lambda i, r, s: (r, pair(i, s))) * u
    a["ams"] = grid("AMS", tri, lambda i, r, s: (r, IMP, pair(i, s)))
    a["tx"], a["tm"] = grid("TX", (trad, reg)), grid("TM", (trad, reg))
    quad = (marg, trad, reg, reg)
    a["qtmfsd"] = grid("QTMFSD", quad) * u
    a["atmfsd"] = grid("ATMFSD", quad)
    a["pt"], a["qtm"] = grid("PT", (marg,)), grid("QTM", (marg,)) * u
    a["qst"] = grid("QST", (marg, reg)) * u
    for k in ("atm", "atf"):
        a[k] = grid(k.upper(), (trad,))
    for k in ("ats", "atd"):
        a[k] = grid(k.upper(), (reg,))
    a["pp"] = grid("PPT", (trad, reg), lambda i, r: (r, i))
    a["qp"] = grid("QPT", (trad, reg), lambda i, r: (r, i)) * u
    a["conshr"] = grid("CONSHR", (trad, reg), lambda i, r: (r, i))
    for src in ("dom", "imp"):
        c = src[0]
        a[f"pp{c}"] = grid("PPS", (trad, reg), lambda i, r, s=src: (leaf(i, s), r))
        a[f"qp{c}"] = grid("QPS", (trad, reg), lambda i, r, s=src: (leaf(i, s), r)) * u
        a[f"pg{c}"] = grid("PGS", (trad, reg), lambda i, r, s=src: (leaf(i, s), r))
        a[f"qg{c}"] = grid("QGS", (trad, reg), lambda i, r, s=src: (leaf(i, s), r)) * u
        a[f"pf{c}"] = grid("PFS", (trad, prod, reg),
                           lambda i, j, r, s=src: (leaf(i, s), pair(j, r)))  # fmt: skip
        a[f"qf{c}"] = grid("QFS", (trad, prod, reg),
                           lambda i, j, r, s=src: (leaf(i, s), pair(j, r))) * u  # fmt: skip
    a["pg"] = grid("PGT", (trad, reg))
    a["qg"] = grid("QGT", (trad, reg)) * u
    a["pgov"] = grid("PGT", (reg,), lambda r: (GOV, r))
    a["qgov"] = grid("QGT", (reg,), lambda r: (GOV, r)) * u
    fj = lambda n, j, r: (n, pair(j, r))  # noqa: E731
    a["pf"] = grid("PFT", (trad, prod, reg), fj)
    a["qf"] = grid("QFT", (trad, prod, reg), fj) * u
    a["af"] = grid("LAMF", (trad, prod, reg), fj)
    a["pfe"] = grid("PFT", (endw, prod, reg), fj)
    a["qfe"] = grid("QFT", (endw, prod, reg), fj) * u
    a["afe"] = grid("LAMF", (endw, prod, reg), fj)
    a["pva"] = grid("PFT", (prod, reg), lambda j, r: (VA, pair(j, r)))
    a["qva"] = grid("QFT", (prod, reg), lambda j, r: (VA, pair(j, r))) * u
    a["ao"] = grid("LAMF", (prod, reg), lambda j, r: (OUT, pair(j, r)))
    a["ava"] = grid("LAMF", (prod, reg), lambda j, r: (VA, pair(j, r)))
    a["pim"] = grid("PIMT", (trad, reg), lambda i, r: (IMP, pair(i, r)))
    a["qim"] = grid("QIMT", (trad, reg), lambda i, r: (IMP, pair(i, r))) * u
    a["qds"] = grid("QDS", (trad, reg)) * u
    eo = lambda e, j, r: (j, pair(e, r))  # noqa: E731
    a["pmes"] = grid("PMES", (endws, prod, reg), eo)
    a["qoes"] = grid("QOES", (endws, prod, reg), eo) * u
    for k in ("Y", "YP", "YG", "SAVE", "QSAVE", "FY", "TPC", "TGC", "TIU", "TFU",
              "TOUT", "TEX", "TIM", "TINC", "QCGDS", "KB", "KE", "KSVCES"):  # fmt: skip
        a[k.lower()] = grid(k, (reg,)) * u
    for k in ("PSAVE", "POP", "U", "UP", "UG", "ETA", "PCGDS", "RORC", "RORE",
              "PPRIV", "AU", "TP", "RENTAL", "CGDSLACK", "PSAVESLACK", "DPPRIV",
              "DPGOV", "DPSAVE", "INCOMESLACK", "AOREG", "AVAREG", "AFREG",
              "AFEREG"):  # fmt: skip
        a[k.lower()] = grid(k, (reg,))
    for k, dom in (("AOSEC", (prod,)), ("AVASEC", (prod,)), ("AFSEC", (prod,)),
                   ("AFESEC", (prod,)), ("AFCOM", (trad,)), ("AFECOM", (endw,)),
                   ("AOALL", (prod, reg)), ("AFALL", (trad, prod, reg)),
                   ("AFEALL", (endw, prod, reg)), ("PROFITSLACK", (prod, reg)),
                   ("TRADSLACK", (trad, reg)), ("ENDWSLACK", (endw, reg)),
                   ("PFACTREAL", (endw, reg))):  # fmt: skip
        a[k.lower()] = grid(k, dom)
    a["pfactwld"], a["rorg"] = scalar("PFACTWLD"), scalar("RORG")
    s = State(a)
    _coefficients(s, cal)
    return s


def _coefficients(s: State, cal: Any) -> None:
    """The TABLO's value coefficients at the state's levels."""
    st, a = cal.sets, s.a
    nt, ne = len(st["TRAD"]), len(st["ENDW"])
    mi = [st["TRAD"].index(m) for m in st["MARG"]]
    pm_e, pm_t, pm_c = s.pm[:ne], s.pm[ne : ne + nt], s.pm[ne + nt]
    a["vxwd"] = s.pfob * s.qxs
    a["viws"] = s.pcif * s.qxs
    a["vims"] = s.pms * s.qxs
    a["vxmd"] = pm_t[:, :, None] * s.qxs
    a["vst"] = pm_t[mi] * s.qst
    a["vtmfsd"] = s.pt[:, None, None, None] * s.qtmfsd
    a["vpa"], a["vga"] = s.pp * s.qp, s.pg * s.qg
    a["vfa"] = s.pf * s.qf
    a["evfa"] = s.pfe * s.qfe
    a["vdpa"], a["vipa"] = s.ppd * s.qpd, s.ppi * s.qpi
    a["vdpm"], a["vipm"] = pm_t * s.qpd, s.pim * s.qpi
    a["vdga"], a["viga"] = s.pgd * s.qgd, s.pgi * s.qgi
    a["vdgm"], a["vigm"] = pm_t * s.qgd, s.pim * s.qgi
    a["vdfa"], a["vifa"] = s.pfd * s.qfd, s.pfi * s.qfi
    a["vdfm"], a["vifm"] = pm_t[:, None] * s.qfd, s.pim[:, None] * s.qfi
    slug = set(st["ENDWS"])
    vfm = np.empty_like(s.qfe)
    for k, e in enumerate(st["ENDW"]):
        if e in slug:
            vfm[k] = s.pmes[st["ENDWS"].index(e)] * s.qfe[k]
        else:
            vfm[k] = pm_e[k][None] * s.qfe[k]
    a["vfm"] = vfm
    a["vom"] = s.pm * s.qo
    a["voa"] = s.ps * s.qo
    a["evoa"] = a["voa"][:ne]
    a["vdm"] = pm_t * s.qds
    a["reginv"] = pm_c * s.qcgds
    a["vdep"] = np.asarray(cal.values["delta"]) * s.pcgds * s.kb
    a["vkb"] = s.pcgds * s.kb
    a["netinv"] = a["reginv"] - a["vdep"]
    a["globinv"] = a["netinv"].sum()
    a["income"] = s.yp + s.yg + s.save
    a["vva"] = s.pva * s.qva
    vxw = a["vxwd"].sum(axis=2)
    vxw[mi] += a["vst"]
    a["vxw"] = vxw
    a["viw"] = a["viws"].sum(axis=1)
    pw_pm = a["vxwd"].sum(axis=2) / a["vxmd"].sum(axis=2)
    vow = s.a["vdm"] * pw_pm + a["vxwd"].sum(axis=2)
    vow[mi] += a["vst"]
    a["vow"] = vow
    a["vwou_parts"] = a["vpa"] + a["vga"] + a["vfa"].sum(axis=1)
    gdp = a["vpa"].sum(axis=0) + a["vga"].sum(axis=0) + a["reginv"]
    gdp = gdp + a["vxwd"].sum(axis=(0, 2)) + a["vst"].sum(axis=0)
    a["gdp"] = gdp - a["viws"].sum(axis=(0, 1))
    a["utilelas"] = (s.eta * s.yp + s.yg + s.save) / a["income"] / cal.data.dparsum


def lnr(b: Arr | float, a: Arr | float) -> Arr:
    """``100 ln(b/a)`` (0 where both are 0: a dead cell)."""
    b_, a_ = np.asarray(b, dtype=float), np.asarray(a, dtype=float)
    out = np.zeros(np.broadcast(b_, a_).shape)
    live = (a_ != 0) & (b_ != 0)
    np.divide(b_, a_, out=out, where=live)
    np.log(out, out=out, where=live)
    return 100.0 * np.where(live, out, 0.0)


def _share(num: Arr, den: Arr | float) -> Arr:
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    out = np.zeros(num.shape)
    np.divide(num, den, out=out, where=den != 0)
    return out


def results(states: Sequence[State], cal: Any) -> Result:
    """Every reported variable over the path ``states`` (``check`` first)."""
    s0, sk = states[0], states[-1]
    st = cal.sets
    nt, ne = len(st["TRAD"]), len(st["ENDW"])
    mi = [st["TRAD"].index(m) for m in st["MARG"]]
    endwc = [k for k, e in enumerate(st["ENDW"]) if e.lower() == "capital"]
    out = Result()
    levels = out.levels

    def lv(name: str, f: Callable[[State], Arr | float]) -> None:
        out[name] = ("pct", lnr(f(sk), f(s0)))

    def chg(name: str, f: Callable[[State], Arr | float]) -> None:
        a0 = np.asarray(f(s0), dtype=float)
        out[name] = ("chg", np.asarray(f(sk), dtype=float) - a0)
        levels[name] = a0

    # ---- levels variables (and exact level forms)
    for name in ("psave", "qsave", "pm", "pim", "ps", "qo", "pfe", "qfe", "pmes",
                 "kb", "pcgds", "pms", "qxs", "pcif", "pfob", "qst", "y", "pop",
                 "qoes", "endwslack", "pgov", "yg", "ug", "ppriv", "yp", "up", "to",
                 "qim", "pg", "qg", "pp", "qp", "tp", "pva", "qva", "pf", "qf", "ao",
                 "ava", "af", "afe", "ams", "aosec", "aoreg", "aoall", "avasec",
                 "avareg", "afcom", "afsec", "afreg", "afall", "afecom", "afesec",
                 "afereg", "afeall", "profitslack", "rental", "ke", "rore", "rorc",
                 "qcgds", "ksvces", "rorg", "cgdslack", "psaveslack", "tx", "txs",
                 "tm", "tms", "qtmfsd", "atmfsd", "atm", "atf", "ats", "atd",
                 "ptrans", "qtm", "pt", "dppriv", "dpgov", "dpsave", "incomeslack",
                 "au", "u", "qds", "tradslack", "pfactreal", "pfactwld"):  # fmt: skip
        lv(name, lambda s, n=name: s.a[n])
    lv("pgd", lambda s: s.pgd)
    lv("qgd", lambda s: s.qgd)
    lv("pgm", lambda s: s.pgi)
    lv("qgm", lambda s: s.qgi)
    lv("ppd", lambda s: s.ppd)
    lv("qpd", lambda s: s.qpd)
    lv("ppm", lambda s: s.ppi)
    lv("qpm", lambda s: s.qpi)
    lv("pfd", lambda s: s.pfd)
    lv("qfd", lambda s: s.qfd)
    lv("pfm", lambda s: s.pfi)
    lv("qfm", lambda s: s.qfi)
    lv("fincome", lambda s: s.fy)
    lv("uepriv", lambda s: s.eta)
    lv("uelas", lambda s: s.utilelas)
    lv("atpd", lambda s: np.broadcast_to(s.tp, (nt, len(st["REG"]))))
    lv("atpm", lambda s: np.broadcast_to(s.tp, (nt, len(st["REG"]))))
    lv("pr", lambda s: s.pm[ne : ne + nt] / s.pim)
    lv("EXPAND", lambda s: s.qcgds[None] / s.qo[endwc])
    lv("vgdp", lambda s: s.gdp)
    lv("vxwfob", lambda s: s.vxw)
    lv("vxwreg", lambda s: s.vxw.sum(axis=0))
    lv("vxwcom", lambda s: s.vxw.sum(axis=1))
    lv("vxwwld", lambda s: s.vxw.sum())
    lv("viwcif", lambda s: s.viw)
    lv("viwreg", lambda s: s.viw.sum(axis=0))
    lv("viwcom", lambda s: s.viw.sum(axis=1))
    lv("valuewu", lambda s: s.vwou_parts.sum(axis=1))
    zero = lambda shape: lambda s: np.ones(shape)  # noqa: E731
    for name, shape in (("dpav", len(st["REG"])), ("dpsum", len(st["REG"]))):
        lv(name, zero(shape))

    # ---- (change) variables with exact end points
    taxes = {"gc": "tgc", "pc": "tpc", "iu": "tiu", "fu": "tfu", "out": "tout",
             "exp": "tex", "imp": "tim", "inc": "tinc"}  # fmt: skip
    for k, t in taxes.items():
        chg(f"del_taxr{k}", lambda s, t=t: s.a[t] / s.income)
    ind = ("tpc", "tgc", "tiu", "tfu", "tout", "tex", "tim")
    chg("del_indtaxr", lambda s: sum(s.a[t] for t in ind) / s.income)
    chg("del_ttaxr", lambda s: sum(s.a[t] for t in (*ind, "tinc")) / s.income)
    chg("DTBALi", lambda s: s.vxw - s.viw)
    chg("DTBAL", lambda s: s.vxw.sum(axis=0) - s.viw.sum(axis=0))
    chg("DTBALR", lambda s: (s.vxw.sum(axis=0) - s.viw.sum(axis=0)) / s.income)

    # ---- Divisia indices: trapezoid over the steps
    steps = list(zip(states[:-1], states[1:], strict=True))

    def chain(inc: Callable[[State, State], Arr]) -> Arr:
        return np.asarray(sum(inc(sa, sb) for sa, sb in steps))

    def tq(w: Callable[[State], Arr], x: Callable[[State], Arr], axis: Any) -> Any:
        """The per-step increment ``sum wbar 100 dln x`` over ``axis``."""

        def inc(sa: State, sb: State) -> Arr:
            wbar = 0.5 * (w(sa) + w(sb))
            return (wbar * lnr(x(sb), x(sa))).sum(axis=axis)

        return inc

    def div(name: str, inc: Callable[[State, State], Arr]) -> None:
        out[name] = ("div", chain(inc))

    incs: dict[str, Callable[[State, State], Arr]] = {}

    def keep(name: str, inc: Callable[[State, State], Arr]) -> None:
        incs[name] = inc
        div(name, inc)

    keep("pfactor", tq(lambda s: _share(s.vom[:ne], s.vom[:ne].sum(axis=0)),
                       lambda s: s.pm[:ne], 0))  # fmt: skip
    keep("pcgdswld", tq(lambda s: s.netinv / s.globinv, lambda s: s.pcgds, 0))
    if cal.raw["rordelta"] == 0:  # GLOBALINV: rorg is the NETINV-weighted rore
        div("rorg", tq(lambda s: s.netinv / s.globinv, lambda s: s.rore, 0))

    def g_cgds(sa: State, sb: State) -> Arr:
        f = lambda s: (s.reginv / s.globinv, s.vdep / s.globinv)  # noqa: E731
        (ra, da), (rb, db) = f(sa), f(sb)
        return (0.5 * (ra + rb) * lnr(sb.qcgds, sa.qcgds)
                - 0.5 * (da + db) * lnr(sb.kb, sa.kb)).sum()  # fmt: skip

    keep("globalcgds", g_cgds)
    keep("walras_sup", lambda sa, sb: incs["pcgdswld"](sa, sb) + g_cgds(sa, sb))

    def w_dem(sa: State, sb: State) -> Arr:
        f = lambda s: s.save / s.globinv  # noqa: E731
        x = lnr(sb.psave, sa.psave) + lnr(sb.qsave, sa.qsave)
        return (0.5 * (f(sa) + f(sb)) * x).sum()

    keep("walras_dem", w_dem)
    keep("walraslack", lambda sa, sb: incs["walras_sup"](sa, sb) - w_dem(sa, sb))

    def p_reg(sa: State, sb: State) -> Arr:
        f = lambda s: np.stack([s.yp, s.yg, s.save]) / s.income  # noqa: E731
        x = np.stack([lnr(sb.ppriv, sa.ppriv), lnr(sb.pgov, sa.pgov),
                      lnr(sb.psave, sa.psave)])  # fmt: skip
        return (0.5 * (f(sa) + f(sb)) * x).sum(axis=0)

    keep("p", p_reg)

    def psw(sa: State, sb: State) -> Arr:
        def w(s: State) -> tuple[Arr, Arr]:
            tot = s.vxw.sum(axis=0)
            return s.vxwd / tot[None, :, None], s.vst / tot

        (xa, ta), (xb, tb) = w(sa), w(sb)
        inc = (0.5 * (xa + xb) * lnr(sb.pfob, sa.pfob)).sum(axis=(0, 2))
        pmm = lambda s: s.pm[ne : ne + nt][mi]  # noqa: E731
        return inc + (0.5 * (ta + tb) * lnr(pmm(sb), pmm(sa))).sum(axis=0)

    keep("psw", psw)
    keep("pdw", tq(lambda s: s.viws / s.viw.sum(axis=0)[None, None, :],
                   lambda s: s.pcif, (0, 1)))  # fmt: skip
    keep("tot", lambda sa, sb: incs["psw"](sa, sb) - incs["pdw"](sa, sb))

    def gdp_parts(s: State, price: bool) -> list[tuple[Arr, Arr, Any]]:
        """(value, x, axis to sum) of each GDP component, with sign."""
        pm_t = s.pm[ne : ne + nt]
        q = not price
        return [
            (s.vga, s.qg if q else s.pg, 0),
            (s.vpa, s.qp if q else s.pp, 0),
            (s.reginv[None], (s.qcgds if q else s.pcgds)[None], 0),
            (
                s.vxwd.transpose(0, 2, 1),
                (s.qxs if q else s.pfob).transpose(0, 2, 1),
                (0, 1),
            ),
            (s.vst, s.qst if q else pm_t[mi], 0),
            (-s.viws, s.qxs if q else s.pcif, (0, 1)),
        ]

    def gdp_index(price: bool) -> Callable[[State, State], Arr]:
        def inc(sa: State, sb: State) -> Arr:
            total = 0.0
            for (va, xa, ax), (vb, xb, _) in zip(gdp_parts(sa, price),
                                                 gdp_parts(sb, price), strict=True):  # fmt: skip
                w = 0.5 * (va / sa.gdp + vb / sb.gdp)
                total = total + (w * lnr(xb, xa)).sum(axis=ax)
            return np.asarray(total)

        return inc

    keep("pgdp", gdp_index(True))
    keep("qgdp", gdp_index(False))
    out["compvalad"] = ("div", lnr(sk.qo[ne:], s0.qo[ne:]) - out["qgdp"][1][None])

    # world trade indices
    def pxw_inc(price: bool) -> Callable[[State, State], Arr]:
        def inc(sa: State, sb: State) -> Arr:
            def w(s: State) -> tuple[Arr, Arr]:
                return _share(s.vxwd, s.vxw[:, :, None]), _share(s.vst, s.vxw[mi])

            (xa, ta), (xb, tb) = w(sa), w(sb)
            x = (lambda s: s.pfob) if price else (lambda s: s.qxs)
            y = (lambda s: s.pm[ne : ne + nt][mi]) if price else (lambda s: s.qst)
            res = (0.5 * (xa + xb) * lnr(x(sb), x(sa))).sum(axis=2)
            res[mi] += 0.5 * (ta + tb) * lnr(y(sb), y(sa))
            return res

        return inc

    def nest(
        inner: str, w: Callable[[State], Arr], axis: int
    ) -> Callable[[State, State], Arr]:
        def inc(sa: State, sb: State) -> Arr:
            return (0.5 * (w(sa) + w(sb)) * incs[inner](sa, sb)).sum(axis=axis)

        return inc

    for p_or_q, price in (("p", True), ("q", False)):
        keep(f"{p_or_q}xw", pxw_inc(price))
        keep(f"{p_or_q}xwreg", nest(f"{p_or_q}xw",
                                    lambda s: _share(s.vxw, s.vxw.sum(axis=0)), 0))  # fmt: skip
        keep(f"{p_or_q}xwcom", nest(f"{p_or_q}xw",
                                    lambda s: _share(s.vxw, s.vxw.sum(axis=1)[:, None]), 1))  # fmt: skip
        keep(f"{p_or_q}xwwld", nest(f"{p_or_q}xwreg",
                                    lambda s: s.vxw.sum(axis=0) / s.vxw.sum(), 0))  # fmt: skip
        x = (lambda s: s.pcif) if price else (lambda s: s.qxs)
        keep(f"{p_or_q}iw", tq(lambda s: _share(s.viws, s.viw[:, None, :]), x, 1))
        keep(f"{p_or_q}iwreg", nest(f"{p_or_q}iw",
                                    lambda s: _share(s.viw, s.viw.sum(axis=0)), 0))  # fmt: skip
        keep(f"{p_or_q}iwcom", nest(f"{p_or_q}iw",
                                    lambda s: _share(s.viw, s.viw.sum(axis=1)[:, None]), 1))  # fmt: skip
    keep("pw", nest("pxw", lambda s: _share(s.vow, s.vow.sum(axis=1)[:, None]), 1))
    keep("qow", tq(lambda s: _share(s.vow, s.vow.sum(axis=1)[:, None]),
                   lambda s: s.qo[ne : ne + nt], 1))  # fmt: skip
    keep("valuew", lambda sa, sb: incs["pw"](sa, sb) + incs["qow"](sa, sb))

    def use_index(price: bool) -> Callable[[State, State], Arr]:
        def inc(sa: State, sb: State) -> Arr:
            tot = 0.0
            for va, vb, xa, xb in (
                (sa.vpa, sb.vpa, sa.pp if price else sa.qp, sb.pp if price else sb.qp),
                (sa.vga, sb.vga, sa.pg if price else sa.qg, sb.pg if price else sb.qg),
            ):
                tot = tot + 0.5 * (va / sa.vwou_parts.sum(axis=1)[:, None]
                                   + vb / sb.vwou_parts.sum(axis=1)[:, None]) * lnr(xb, xa)  # fmt: skip
            tot = np.asarray(tot).sum(axis=1)
            fa = sa.vfa / sa.vwou_parts.sum(axis=1)[:, None, None]
            fb = sb.vfa / sb.vwou_parts.sum(axis=1)[:, None, None]
            xa, xb = (sa.pf, sb.pf) if price else (sa.qf, sb.qf)
            return tot + (0.5 * (fa + fb) * lnr(xb, xa)).sum(axis=(1, 2))

        return inc

    keep("pwu", use_index(True))
    keep("qowu", use_index(False))
    _tot_decomposition(states, cal, keep, incs)
    ev = ev_household(states, cal)
    for name in ("yev", "ypev", "ygev", "ysaveev", "qsaveev", "qpev", "upev", "ugev",
                 "ueprivev", "uelasev"):  # fmt: skip
        out[name] = ("div", ev[-1][name])
    out["dpavev"] = ("div", np.zeros(len(st["REG"])))
    ev_level = ev[-1]["incomeev"] - ev[0]["incomeev"]
    out["EV"] = ("chg", ev_level)
    out.levels["EV"] = ev[0]["incomeev"]
    out["WEV"] = ("chg", np.asarray(ev_level.sum()))
    out.levels["WEV"] = np.asarray(ev[0]["incomeev"].sum())
    for name, v in linear_changes(states, cal, ev, incs["pxwwld"]).items():
        out[name] = ("lin", np.asarray(v))
    return out


def _tot_decomposition(
    states: Sequence[State], cal: Any, keep: Any, incs: dict
) -> None:
    """EXPPRICE, IMPPRICE1, WRLDPRICEi, WRLDPRICE, c1/c2/c3, TOT2eq."""
    st = cal.sets
    nt, ne = len(st["TRAD"]), len(st["ENDW"])
    mi = [st["TRAD"].index(m) for m in st["MARG"]]

    def coef(s: State) -> dict[str, Arr]:
        vxwd, vst, vtm = s.vxwd, s.vst, s.vtmfsd
        exp_ir = vxwd.sum(axis=2)
        exp_ir[mi] += vst
        sx_irs = _share(vxwd, exp_ir[:, :, None])  # zero_by_zero default 0
        sxt = np.zeros_like(exp_ir)
        sxt[mi] = _share(vst, exp_ir[mi])
        vticomm = vtm.sum(axis=(1, 2))  # (M, S)
        viwdirall = vxwd.sum(axis=1)
        viwdirall[mi] += vticomm
        sm_irs = vxwd / viwdirall[:, None, :]
        smt = np.zeros_like(viwdirall)
        smt[mi] = vticomm / viwdirall[mi]
        sx_ir = exp_ir / exp_ir.sum(axis=0)
        sm_ir = viwdirall / viwdirall.sum(axis=0)
        sw_ir = exp_ir / exp_ir.sum(axis=1)[:, None]
        sw_i = exp_ir.sum(axis=1) / exp_ir.sum()
        return {"sx_irs": sx_irs, "sxt": sxt, "sm_irs": sm_irs, "smt": smt,
                "sx_ir": sx_ir, "sm_ir": sm_ir, "sw_ir": sw_ir, "sw_i": sw_i}  # fmt: skip

    def avg(sa: State, sb: State, k: str) -> Arr:
        return 0.5 * (coef(sa)[k] + coef(sb)[k])

    def px_ir(sa: State, sb: State) -> Arr:
        res = (avg(sa, sb, "sx_irs") * lnr(sb.pfob, sa.pfob)).sum(axis=2)
        pmm = lambda s: s.pm[ne : ne + nt]  # noqa: E731
        return res + avg(sa, sb, "sxt") * lnr(pmm(sb), pmm(sa))

    def pm_ir(sa: State, sb: State) -> Arr:
        res = (avg(sa, sb, "sm_irs") * lnr(sb.pfob, sa.pfob)).sum(axis=1)
        smt = avg(sa, sb, "smt")
        res[mi] += smt[mi] * lnr(sb.pt, sa.pt)[:, None]
        return res

    keep("px_ir", px_ir)
    keep("pm_ir", pm_ir)
    keep("px_i", lambda sa, sb: (avg(sa, sb, "sw_ir") * px_ir(sa, sb)).sum(axis=1))
    keep("px_", lambda sa, sb: (avg(sa, sb, "sw_i") * incs["px_i"](sa, sb)).sum())

    def c1(sa: State, sb: State) -> Arr:
        d = incs["px_i"](sa, sb) - incs["px_"](sa, sb)
        return (avg(sa, sb, "sx_ir") - avg(sa, sb, "sm_ir")) * d[:, None]

    def c2(sa: State, sb: State) -> Arr:
        return avg(sa, sb, "sx_ir") * (px_ir(sa, sb) - incs["px_i"](sa, sb)[:, None])

    def c3(sa: State, sb: State) -> Arr:
        return avg(sa, sb, "sm_ir") * (pm_ir(sa, sb) - incs["px_i"](sa, sb)[:, None])

    keep("c1_ir", c1)
    keep("c2_ir", c2)
    keep("c3_ir", c3)
    keep("c1_r", lambda sa, sb: c1(sa, sb).sum(axis=0))
    keep("c2_r", lambda sa, sb: c2(sa, sb).sum(axis=0))
    keep("c3_r", lambda sa, sb: c3(sa, sb).sum(axis=0))
    keep("tot2", lambda sa, sb: (c1(sa, sb) + c2(sa, sb) - c3(sa, sb)).sum(axis=0))


def percent(kind: str, raw: Arr) -> Arr:
    """A raw result as GEMPACK reports it (percent, or the change)."""
    if kind in ("pct", "div"):
        return 100.0 * np.expm1(raw / 100.0)
    return raw


def richardson(k: Result, k2: Result) -> Result:
    """Combine a K-step and a 2K-step path: ``(4 X_2K - X_K)/3`` in raw units
    (log changes or changes); the trapezoid error falls 4x per doubling."""
    out = Result({n: (kind, (4.0 * k2[n][1] - k[n][1]) / 3.0)
                  for n, (kind, _) in k.items()})  # fmt: skip
    out.levels.update(k2.levels)
    return out


_ = (TOT,)


def ev_household(states: Sequence[State], cal: Any, substeps: int = 16) -> list[dict]:
    """The EV household (GOVUSHD ... EVREG) integrated along the path: the
    CDE at the ``check`` prices (PRIVDMNDSEV has no price term) driven by the
    path's utility ``u``, with ``uelasev = XSHRPRIV ueprivev`` read from the
    actual economy (UTILITELASTICEV), which makes it path-dependent: no levels
    form. Per step, ``ln U`` and ``XSHRPRIV`` are interpolated linearly and the
    ODE is integrated with RK4 over ``substeps``. Returns, per path state, the
    EV household's levels (``incomeev``, ``utilelasev``, ``vpaev``...) and the
    log changes (x100) from the start of its percent variables."""
    d = cal.data
    alpha = 1.0 - d.subpar  # (T, R)
    inc = d.incpar

    def rates(vpaev: Arr, uelev: Arr, du: Arr, xp: Arr) -> dict[str, Arr]:
        conshr = vpaev / vpaev.sum(axis=0)
        ue = (conshr * inc).sum(axis=0)
        ey = (inc * (1 - alpha) + (conshr * inc * alpha).sum(axis=0)) / ue
        ey = ey + alpha - (conshr * alpha).sum(axis=0)
        xw = conshr * inc / ue
        kappa = (xw * (ey - 1)).sum(axis=0)
        yev = uelev * du
        ypev = yev / (1 + (1 - xp) * kappa)
        uepriv = kappa * ypev
        uelas = xp * uepriv
        ygev = yev + uelas
        return {"yev": yev, "ypev": ypev, "ygev": ygev, "ysaveev": ygev,
                "qsaveev": ygev, "qpev": ey * ypev, "upev": ypev / ue,
                "ugev": ygev, "ueprivev": uepriv, "uelasev": uelas}  # fmt: skip

    s0 = states[0]
    vpaev = s0.vpa.copy()
    uelev = s0.utilelas.copy()
    incomeev = s0.income.copy()
    logs = {k: np.zeros_like(v) for k, v in rates(vpaev, uelev, 0 * s0.u,
                                                   s0.yp / s0.income).items()}  # fmt: skip
    path = [{"incomeev": incomeev.copy(), "utilelasev": uelev.copy(),
             "vpaev": vpaev.copy(), **{k: v.copy() for k, v in logs.items()}}]  # fmt: skip
    for sa, sb in zip(states[:-1], states[1:], strict=True):
        du = lnr(sb.u, sa.u)  # x100 over the step
        xa, xb = sa.yp / sa.income, sb.yp / sb.income
        h = 1.0 / substeps
        for n in range(substeps):
            t0 = n * h

            def f(t: float, y: tuple[Arr, Arr]) -> dict[str, Arr]:
                return rates(y[0], y[1], du, xa + (xb - xa) * t)

            def step(
                y: tuple[Arr, Arr], r: dict[str, Arr], c: float
            ) -> tuple[Arr, Arr]:
                return (
                    y[0] * np.exp(c * r["qpev"] / 100),
                    y[1] * np.exp(c * r["uelasev"] / 100),
                )

            y0 = (vpaev, uelev)
            k1 = f(t0, y0)
            k2 = f(t0 + h / 2, step(y0, k1, h / 2))
            k3 = f(t0 + h / 2, step(y0, k2, h / 2))
            k4 = f(t0 + h, step(y0, k3, h))
            avg = {k: (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k]) / 6 for k in k1}
            vpaev = vpaev * np.exp(h * avg["qpev"] / 100)
            uelev = uelev * np.exp(h * avg["uelasev"] / 100)
            incomeev = incomeev * np.exp(h * avg["yev"] / 100)
            for k in logs:
                logs[k] = logs[k] + h * avg[k]
        path.append({"incomeev": incomeev.copy(), "utilelasev": uelev.copy(),
                     "vpaev": vpaev.copy(), **{k: v.copy() for k, v in logs.items()}})  # fmt: skip
    return path


def linear_changes(states: Sequence[State], cal: Any, ev: list[dict],
                   pxwwld: Callable[[State, State], Arr]) -> dict[str, Arr]:  # fmt: skip
    """The ``(linear,change)`` variables (EV_DECOMPOSITION, WORLDEV, the CNT*
    contributions): the trapezoid sum over the steps of their right-hand
    sides, coefficients at both ends of a step averaged, percent changes
    ``100 dln x``. ``pop``, ``dppriv``, ``dpgov``, ``dpsave`` never move in
    these runs: their terms are 0 (``CNTpopr``, ``CNTdpar``)."""
    st = cal.sets
    nt, ne = len(st["TRAD"]), len(st["ENDW"])
    mi = [st["TRAD"].index(m) for m in st["MARG"]]
    nr = len(st["REG"])

    def coef(s: State, e: dict) -> dict[str, Arr]:
        f = 0.01 * (e["utilelasev"] / s.utilelas) * (e["incomeev"] / s.income)
        vom_p, voa_p = s.vom[ne:], s.voa[ne:]
        return {
            "f": f,
            "ptax": s.vom - s.voa, "etax": s.evfa - s.vfm, "iftax": s.vifa - s.vifm,
            "dftax": s.vdfa - s.vdfm, "iptax": s.vipa - s.vipm, "dptax": s.vdpa - s.vdpm,
            "igtax": s.viga - s.vigm, "dgtax": s.vdga - s.vdgm,
            "xtaxd": s.vxwd - s.vxmd, "mtax": s.vims - s.viws,
            "voa_e": s.voa[:ne], "voa_p": voa_p, "vdep": s.vdep, "vva": s.vva,
            "vfa_e": s.evfa, "vfa_t": s.vfa, "vtmfsd": s.vtmfsd, "vims": s.vims,
            "vxwd": s.vxwd, "vst": s.vst, "netinv": s.netinv, "save": s.save,
            "vtmd": s.vtmfsd.sum(axis=(1, 2)), "vom_p": vom_p,
        }  # fmt: skip

    out: dict[str, Arr] = {}

    def add(name: str, v: Arr) -> None:
        out[name] = out.get(name, 0.0) + v

    for k, (sa, sb) in enumerate(zip(states[:-1], states[1:], strict=True)):
        ca, cb = coef(sa, ev[k]), coef(sb, ev[k + 1])

        fa, fb = ca["f"], cb["f"]

        def fx(key: str, x: Arr, f_axis: Any = None) -> Arr:
            """``trapezoid of f(r) V`` times ``x`` (f broadcast on the last axis
            unless ``f_axis`` says which axis is the region)."""
            va, vb = ca[key], cb[key]
            if f_axis is None:
                wa, wb = va * fa, vb * fb
            else:
                shape = [1] * va.ndim
                shape[f_axis] = nr
                wa, wb = va * fa.reshape(shape), vb * fb.reshape(shape)
            return 0.5 * (wa + wb) * x

        g = lambda name: lnr(getattr(sb, name), getattr(sa, name))  # noqa: E731
        qo, qfe, kb = g("qo"), g("qfe"), g("kb")
        qfm, qfd = g("qfi"), g("qfd")
        qpm, qpd, qgm, qgd = g("qpi"), g("qpd"), g("qgi"), g("qgd")
        qxs = g("qxs")
        ao, ava, af, afe = g("ao"), g("ava"), g("af"), g("afe")
        atm, ams, pfob, pt = g("atmfsd"), g("ams"), g("pfob"), g("pt")
        pm, pcgds, psave = g("pm"), g("pcgds"), g("psave")
        pw = pxwwld(sa, sb)
        c_qoir = fx("ptax", qo)
        c_qfe = fx("etax", qfe)
        c_qfm, c_qfd = fx("iftax", qfm), fx("dftax", qfd)
        c_qpm, c_qpd = fx("iptax", qpm), fx("dptax", qpd)
        c_qgm, c_qgd = fx("igtax", qgm), fx("dgtax", qgd)
        c_qxs = fx("xtaxd", qxs, f_axis=1)  # XTAXD(i,r,s) with f(r)
        c_qim = fx("mtax", qxs)  # MTAX(i,s,r) with f(r): r the last axis
        add("CNTqoir", c_qoir)
        add("CNTqor", c_qoir.sum(axis=0))
        add("CNTqfeijr", c_qfe)
        add("CNTqfeir", c_qfe.sum(axis=1))
        add("CNTqfer", c_qfe.sum(axis=(0, 1)))
        for nm, c in (("qfm", c_qfm), ("qfd", c_qfd)):
            add(f"CNT{nm}ijr", c)
            add(f"CNT{nm}ir", c.sum(axis=1))
            add(f"CNT{nm}r", c.sum(axis=(0, 1)))
        for nm, c in (("qpm", c_qpm), ("qpd", c_qpd), ("qgm", c_qgm), ("qgd", c_qgd)):
            add(f"CNT{nm}ir", c)
            add(f"CNT{nm}r", c.sum(axis=0))
        add("CNTqxsirs", c_qxs)
        add("CNTqxsr", c_qxs.sum(axis=(0, 2)))
        add("CNTqimisr", c_qim)
        add("CNTqimr", c_qim.sum(axis=(0, 1)))
        alleff = (c_qoir.sum(axis=0) + c_qfe.sum(axis=(0, 1)) + c_qfm.sum(axis=(0, 1))
                  + c_qfd.sum(axis=(0, 1)) + c_qpm.sum(axis=0) + c_qpd.sum(axis=0)
                  + c_qgm.sum(axis=0) + c_qgd.sum(axis=0) + c_qxs.sum(axis=(0, 2))
                  + c_qim.sum(axis=(0, 1)))  # fmt: skip
        add("CNTalleffr", alleff)
        e_part = c_qoir[:ne] + c_qfe.sum(axis=1)
        t_part = (c_qoir[ne : ne + nt] + c_qfm.sum(axis=1) + c_qfd.sum(axis=1) + c_qpm
                  + c_qpd + c_qgm + c_qgd + c_qxs.sum(axis=2) + c_qim.sum(axis=1))  # fmt: skip
        add("CNTalleffir", np.concatenate([e_part, t_part]))
        # terms of trade and investment-saving
        exp_part = fx("vxwd", pfob - pw, f_axis=1).sum(axis=(0, 2))
        exp_part = exp_part + fx("vst", pm[ne : ne + nt][mi] - pw).sum(axis=0)
        imp_part = fx("vxwd", pfob - pw).sum(axis=(0, 1))
        imp_part = imp_part + fx("vtmd", (pt - pw)[:, None]).sum(axis=0)
        add("CNTtotr", exp_part - imp_part)
        cgds = fx("netinv", pcgds - pw) - fx("save", psave - pw)
        add("CNTcgdsr", cgds)
        c_endw = fx("voa_e", qo[:ne])
        c_kb = fx("vdep", kb)
        add("CNTendwir", c_endw)
        add("CNTendwr", c_endw.sum(axis=0) - c_kb)
        add("CNTkbr", -c_kb)
        c_ao = fx("voa_p", ao)
        c_afe = fx("vfa_e", afe)
        c_ava = fx("vva", ava)
        c_af = fx("vfa_t", af)
        c_atr = fx("vtmfsd", atm)  # VTMFSD(m,i,s,r) atmfsd, f(r): destination last
        c_ams = fx("vims", ams)  # VIMS(i,s,r) ams(i,s,r), f(r)
        add("CNTtech_aoir", c_ao)
        add("CNTtech_aor", c_ao.sum(axis=0))
        add("CNTtech_afeijr", c_afe)
        add("CNTtech_afer", c_afe.sum(axis=(0, 1)))
        add("CNTtech_avajr", c_ava)
        add("CNTtech_avar", c_ava.sum(axis=0))
        add("CNTtech_afijr", c_af)
        add("CNTtech_afr", c_af.sum(axis=(0, 1)))
        add("CNTtech_atrr", c_atr.sum(axis=(0, 1, 2)))
        add("CNTtech_afmfdsd", c_atr)  # EVSCALFACT(s): s is the last axis
        add("CNTtech_amsr", c_ams.sum(axis=(0, 1)))
        add("CNTtech_amsirs", fx("vims", ams, f_axis=1))  # EVSCALFACT(r), r source
        tech = (c_ao.sum(axis=0) + c_afe.sum(axis=(0, 1)) + c_ava.sum(axis=0)
                + c_af.sum(axis=(0, 1)) + c_atr.sum(axis=(0, 1, 2)) + c_ams.sum(axis=(0, 1)))  # fmt: skip
        add("CNTtechr", tech)
        trade = (fx("vxwd", pfob, f_axis=1).sum(axis=(0, 2))
                 + fx("vst", pm[ne : ne + nt][mi]).sum(axis=0)
                 + fx("netinv", pcgds) - fx("vxwd", pfob).sum(axis=(0, 1))
                 - fx("vtmd", pt[:, None]).sum(axis=0) - fx("save", psave))  # fmt: skip
        add("EV_ALT", alleff + c_endw.sum(axis=0) - c_kb + tech + trade)
    zero = np.zeros(nr)
    out["CNTpopr"] = zero
    out["CNTdpar"] = zero.copy()
    out["WEV_ALT"] = np.asarray(out["EV_ALT"]).sum()
    return out

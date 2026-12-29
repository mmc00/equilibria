"""GTAP v7's other % variables in GEMPACK's names, from equilibria levels (MAR-345).

``gtap7.yaml`` translates the variables GEMPACK also stores in levels (the 32 of
:func:`~equilibria.compare.gtap7_side.gempack_pct`). This module adds the rest of the %
variables of ``gtapv7.tab`` (RunGTAP 3.75, model 7.0), each from the equation that
defines it there:

- **direct**: a model variable, or a price times one plus an agent's tax rate
  (``ppd = pd·(1+dintx[hhd])``); the % change of its level.
- **combination**: a sum or difference of % variables (``tot = psw - pdw``,
  ``pfactreal = pes - ppriv``); GEMPACK integrates it exactly, so the level is the
  product or ratio of the levels.
- **value**: a value aggregate (``vxwreg``, ``ywld``); the % change of the sum.
- **index**: a share-weighted sum of % changes (``pxwreg``, ``qow``, ``psw``): a Divisia
  index along GEMPACK's path, written here as a Törnqvist index (weights: the mean of
  the shares before and after). Equal to second order; the gap is what the tests
  measure.

A cell whose level (or, for a price, whose quantity) is 0 before the shock has no %
change; it is listed in the second dict, as ``gempack_pct`` does. :data:`EXCLUDED` names
the variables left out and why.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable
from collections.abc import Mapping as AbcMapping

from equilibria.compare.gtap7_side import DATA, MARGIN_AGENT, ROUNDING, Levels, Pct

AGENTS = {
    "p": "hhd",
    "g": "gov",
    "i": "inv",
}  # GEMPACK's agent letter -> equilibria agent

# Model variables this module reads, beyond gtap7_side.EQ_VARS.
REPORT_VARS = (
    "xaa", "pa", "pmt", "mintx", "va", "nd", "px", "pnd", "u", "uh", "ug", "yc", "yg",
    "rorc", "kapEnd", "kstock", "gdpmp", "arent", "pg", "phi", "phip", "facty", "rsav", "psave",
    "pmcif", "pm", "pwmg", "ptmg", "xtmg", "xmgm", "x", "p_rai", "pp_rai", "pfa", "pfy",
    "rorg", "pe", "xft",
)  # fmt: skip

# GEMPACK % variables not translated, and why. The policy instruments (tm, to, tms...,
# every row of templates/gtap/gempack_instruments.yaml) are the inputs of a run, not
# results: :func:`excluded` adds them.
EXCLUDED = {
    "c1_cr": "terms-of-trade decomposition: a contribution in % points along the path",
    "c1_r": "terms-of-trade decomposition: a contribution in % points along the path",
    "c2_cr": "terms-of-trade decomposition: a contribution in % points along the path",
    "c2_r": "terms-of-trade decomposition: a contribution in % points along the path",
    "c3_cr": "terms-of-trade decomposition: a contribution in % points along the path",
    "c3_r": "terms-of-trade decomposition: a contribution in % points along the path",
    "tot2": "the sum of the terms-of-trade contributions (c1_r + c2_r - c3_r)",
    "pm_cr": "a terms-of-trade decomposition price with path-dependent shares (SM_CRS)",
}

Cells = dict[tuple[str, ...], tuple[float, float]]  # GEMPACK cell -> (pre, post)

_CAR, _CR, _AR, _EAR, _ER, _C, _R = (
    ("COMM", "ACTS", "REG"), ("COMM", "REG"), ("ACTS", "REG"), ("ENDW", "ACTS", "REG"),
    ("ENDW", "REG"), ("COMM",), ("REG",),
)  # fmt: skip
# GEMPACK sets of every variable this module (and ev_pct) writes, in GEMPACK's order
REPORT_DIMS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("qfa", "pfa", "pfd", "pfm", "qca", "pca", "ps"), _CAR),
    **dict.fromkeys(
        ("qpa", "qga", "qia", "ppa", "pga", "pia", "ppd", "pgd", "pid", "ppm", "pgm", "pim",
         "vxwfob", "vmwcif", "pmw", "qmw", "qpev"), _CR),
    **dict.fromkeys(("qva", "qint", "po", "pint", "compvalad", "pb"), _AR),
    **dict.fromkeys(
        ("u", "up", "ug", "yp", "yg", "rorc", "ke", "vgdp", "rental", "pgov", "uelas",
         "uepriv", "fincome", "psave", "ppriv", "qsave", "vxwreg", "vmwreg", "pxwreg",
         "qxwreg", "pmwreg", "qmwreg", "psw", "pdw", "tot", "p", "yev", "ypev", "ygev",
         "ysaveev", "qsaveev", "upev", "ugev", "uelasev", "ueprivev"), _R),
    **dict.fromkeys(("pfob", "pcif", "pmds", "ptrans"), ("COMM", "REG", "REG")),
    **dict.fromkeys(("qtm", "pt"), ("MARG",)),
    "qtmfsd": ("MARG", "COMM", "REG", "REG"),
    **dict.fromkeys(("pfe", "pes", "peb", "pfactreal"), _EAR),
    **dict.fromkeys(("pefactreal", "pebfactreal", "expand", "qe"), _ER),
    **dict.fromkeys(
        ("vxwcom", "vmwcom", "pxwcom", "qxwcom", "pmwcom", "qmwcom", "pw", "qow", "valuew",
         "pwu", "qowu", "valuewu"), _C),
    **dict.fromkeys(
        ("rorg", "pcgdswld", "globalcgds", "walras_sup", "walras_dem", "walraslack", "ywld",
         "vxwwld", "pxwwld", "qxwwld"), ()),
}  # fmt: skip


def report_pct(
    levels: Levels,
    base: Pct,
    xscale: AbcMapping[tuple[str, str], float],
    endwms: Collection[str],
    pre: str = "check",
    post: str = "shock",
    capital: Collection[str] = ("Capital",),
) -> tuple[Pct, dict[str, set]]:
    """``(% changes, cells with no % change)`` of every variable this module translates,
    from ``levels`` (:data:`REPORT_VARS` and ``gtap7_side.EQ_VARS``, keys ending with
    the period), ``base`` (``gempack_pct``'s % changes, the components of the
    combinations and indices) and ``xscale[(r, agent)]`` (the model divides each
    activity's quantities by it: a sum across agents needs them back in data units).
    ``endwms``: the mobile and sluggish endowments (ENDWMS; ``sets.mf`` and
    ``sets.sf``), where ``pefactreal`` and ``pebfactreal`` are defined.
    ``capital``: the capital factors (ENDWC), where ``expand`` is."""
    r = _Report(levels, base, xscale, set(endwms), pre, post, set(capital))
    return r.pct, r.zero


class _Report:
    def __init__(
        self,
        levels: Levels,
        base: Pct,
        xscale: AbcMapping,
        endwms: set[str],
        pre: str,
        post: str,
        capital: set[str],
    ) -> None:
        self.lv, self.xscale, self.pre, self.post = levels, xscale, pre, post
        self.endwms = endwms
        self.capital = capital
        self.pct: Pct = {}
        self.zero: dict[str, set] = {}
        self.acts = {a for (_, a, _) in levels["xp"]}
        self.ratio = {
            v: {k: 1.0 + x / 100.0 for k, x in t.items()} for v, t in base.items()
        }
        self._direct()
        self._values()
        self._combinations()
        self._indices()

    # --- helpers -----------------------------------------------------------------------

    def cells(self, var: str) -> dict[tuple[str, ...], tuple[float, float]]:
        """``{index: (pre, post)}`` of a model variable."""
        out: dict[tuple[str, ...], list[float]] = defaultdict(lambda: [0.0, 0.0])
        empty = set()  # 0 in the data (``gtap7_side.no_flow``)
        for (*idx, period), x in self.lv[var].items():
            if period == DATA and x == 0.0:
                empty.add(tuple(idx))
            if period == self.pre:
                out[tuple(idx)][0] = x
            elif period == self.post:
                out[tuple(idx)][1] = x
        return {
            k: (0.0 if k in empty and abs(a) < ROUNDING else a, b)
            for k, (a, b) in out.items()
        }

    def unscaled(self, var: str, agent_pos: int) -> Cells:
        """A quantity in data units: the model's level over ``xscale[(r, agent)]``
        (``r`` first, the agent at ``agent_pos``)."""
        return {
            k: tuple(x / self.xscale.get((k[0], k[agent_pos]), 1.0) for x in t)
            for k, t in self.cells(var).items()
        }

    def put(self, name: str, cells: Cells, flow: AbcMapping | None = None) -> None:
        """Record ``name`` from its levels; a cell is undefined where its level (or its
        ``flow``'s level, for a price) is 0 before the shock."""
        pct, zero = {}, set()
        for k, (a, b) in cells.items():
            w = flow[k][0] if flow is not None and k in flow else a
            if a == 0.0 or w == 0.0:
                zero.add(k)
                continue
            pct[k] = 100.0 * (b / a - 1.0)
        self.pct[name] = pct
        if zero:
            self.zero[name] = zero
        self.ratio[name] = {k: 1.0 + x / 100.0 for k, x in pct.items()}

    def perm(
        self, var: str, order: Callable[[tuple], tuple], keep=lambda k: True
    ) -> Cells:
        return {order(k): t for k, t in self.cells(var).items() if keep(k)}

    def agent_price(self, price: str, tax: str, agent: str | None) -> Cells:
        """``price[r,c]·(1 + tax[r,c,agent])``, by activity when ``agent`` is None."""
        p = self.cells(price)
        out: Cells = {}
        for (r, c, a), (t0, t1) in self.cells(tax).items():
            if (a in self.acts) if agent is None else (a == agent):
                key = (c, a, r) if agent is None else (c, r)
                out[key] = (p[(r, c)][0] * (1 + t0), p[(r, c)][1] * (1 + t1))
        return out

    # --- direct ------------------------------------------------------------------------

    def _direct(self) -> None:
        acts = self.acts
        by_act = {"keep": lambda k: k[2] in acts, "order": lambda k: (k[1], k[2], k[0])}
        xaa_act = self.perm("xaa", **by_act)
        xda = self.cells("xda")
        xma = self.cells("xma")
        self.put("qfa", xaa_act)
        self.put("pfa", self.perm("pa", **by_act), xaa_act)
        self.put("pfd", self.agent_price("pd", "dintx", None),
                 {(c, a, r): t for (r, c, a), t in xda.items()})  # fmt: skip
        self.put("pfm", self.agent_price("pmt", "mintx", None),
                 {(c, a, r): t for (r, c, a), t in xma.items()})  # fmt: skip
        for x, agent in AGENTS.items():

            def keep(k, agent=agent):
                return k[2] == agent

            def order(k):
                return (k[1], k[0])

            q = self.perm("xaa", order, keep)
            self.put(f"q{x}a", q)
            self.put(f"p{x}a", self.perm("pa", order, keep), q)
            self.put(f"p{x}d", self.agent_price("pd", "dintx", agent),
                     {order(k): t for k, t in xda.items() if keep(k)})  # fmt: skip
            self.put(f"p{x}m", self.agent_price("pmt", "mintx", agent),
                     {order(k): t for k, t in xma.items() if keep(k)})  # fmt: skip
        ar = {"order": lambda k: (k[1], k[0])}
        for name, var in (("qva", "va"), ("qint", "nd"), ("po", "px"), ("pint", "pnd")):
            self.put(name, self.perm(var, **ar))
        for name, var in (
            ("u", "u"), ("up", "uh"), ("ug", "ug"), ("yp", "yc"), ("yg", "yg"),
            ("rorc", "rorc"), ("ke", "kapEnd"), ("vgdp", "gdpmp"), ("rental", "arent"),
            ("pgov", "pg"), ("uelas", "phi"), ("uepriv", "phip"), ("fincome", "facty"),
            ("psave", "psave"),
        ):  # fmt: skip
            self.put(name, self.cells(var))
        rsav, psave = self.cells("rsav"), self.cells("psave")
        self.put(
            "qsave",
            {k: (a / psave[k][0], b / psave[k][1]) for k, (a, b) in rsav.items()},
        )
        trade = {"order": lambda k: (k[1], k[0], k[2])}  # (s,c,d) -> (c,s,d)
        xw = self.perm("xw", **trade)
        for name, var in (
            ("pfob", "pefob"),
            ("pcif", "pmcif"),
            ("pmds", "pm"),
            ("ptrans", "pwmg"),
        ):
            self.put(name, self.perm(var, **trade), xw)
        xtmg = self.cells("xtmg")
        self.put("qtm", xtmg)
        self.put("pt", self.cells("ptmg"), xtmg)
        self.put("qtmfsd", self.perm("xmgm", lambda k: (k[0], k[2], k[1], k[3])))
        make = {"order": lambda k: (k[2], k[1], k[0])}  # (r,a,c) -> (c,a,r)
        x = self.perm("x", **make)
        self.put("qca", x)
        # E_ps: pca = ps + to (pca is the basic, tax-inclusive price; ps the supply price)
        self.put("pca", self.perm("pp_rai", **make), x)
        self.put("ps", self.perm("p_rai", **make), x)
        fac = {"order": lambda k: (k[1], k[2], k[0])}  # (r,e,a) -> (e,a,r)
        xf = self.perm("xf", **fac)
        for name, var in (("pfe", "pfa"), ("pes", "pfy"), ("peb", "pf")):
            self.put(name, self.perm(var, **fac), xf)
        self.put("rorg", self.cells("rorg"))

    # --- values ------------------------------------------------------------------------

    def _values(self) -> None:
        """Value flows of the .tab in levels (model units: shares and ratios only)."""
        xw, pefob, pmcif = self.cells("xw"), self.cells("pefob"), self.cells("pmcif")
        pe, pd = self.cells("pe"), self.cells("pd")
        self.vfob = {
            (c, s, d): _mul(pefob[(s, c, d)], q) for (s, c, d), q in xw.items()
        }
        self.vcif = {
            (c, s, d): _mul(pmcif[(s, c, d)], q) for (s, c, d), q in xw.items()
        }
        self.vxsb = {(c, s, d): _mul(pe[(s, c, d)], q) for (s, c, d), q in xw.items()}
        self.vst = {
            (c, r): _mul(pd[(r, c)], q)
            for (r, c, a), q in self.cells("xda").items()
            if a == MARGIN_AGENT and q[0] != 0.0
        }
        self.vxw = _add(_sum(self.vfob, lambda k: (k[0], k[1])), self.vst)
        self.vmcif = _sum(self.vcif, lambda k: (k[0], k[2]))
        pa, xaa = self.cells("pa"), self.unscaled("xaa", 2)
        self.vpur = {k: _mul(pa[k], q) for k, q in xaa.items()}  # (r,c,agent)
        self.vdb = _sum(
            {k: _mul(pd[(k[0], k[1])], q) for k, q in self.unscaled("xda", 2).items()
             if k[2] != MARGIN_AGENT},
            lambda k: (k[1], k[0]),
        )  # fmt: skip
        for name, table in (
            ("vxwfob", self.vxw),
            ("vxwreg", _sum(self.vxw, lambda k: (k[1],))),
            ("vxwcom", _sum(self.vxw, lambda k: (k[0],))),
            ("vxwwld", _sum(self.vxw, lambda k: ())),
            ("vmwcif", self.vmcif),
            ("vmwreg", _sum(self.vmcif, lambda k: (k[1],))),
            ("vmwcom", _sum(self.vmcif, lambda k: (k[0],))),
            ("ywld", _sum(self.cells("regy"), lambda k: ())),
            ("walras_dem", _sum(self.cells("rsav"), lambda k: ())),
        ):
            self.put(name, table)
        self.put("valuewu", _sum(
            {k: v for k, v in self.vpur.items() if k[2] != "inv" and k[2] != MARGIN_AGENT},
            lambda k: (k[1],),
        ))  # fmt: skip

    # --- combinations ------------------------------------------------------------------

    def combine(
        self, name: str, terms: Iterable[tuple[str, Callable, int]], cells
    ) -> None:
        """``name[k] = sum of sign * term[f(k)]`` in % changes: a product of ratios."""
        terms = list(terms)
        out = {}
        for k in cells:
            try:
                out[k] = (1.0, math.prod(self.ratio[v][f(k)] ** s for v, f, s in terms))
            except KeyError:
                continue
        self.put(name, out)

    def _combinations(self) -> None:
        # E_ppriv: ppa weighted by household purchases (CONSHR), before its users
        groups: dict[tuple, list] = defaultdict(list)
        for (rr, c, a), w in self.vpur.items():
            x = self.ratio["ppa"].get((c, rr))
            if a == "hhd" and x is not None and w[0] != 0.0:
                groups[(rr,)].append((w, x))
        self.index("ppriv", groups)
        self.combine("pfactreal", [("pes", lambda k: k, 1), ("ppriv", lambda k: (k[2],), -1)],
                     self.ratio["pes"])  # fmt: skip
        self.combine("pefactreal", [("pe", lambda k: k, 1), ("ppriv", lambda k: (k[1],), -1)],
                     [k for k in self.ratio["pe"] if k[0] in self.endwms])  # fmt: skip
        self.combine("compvalad", [("qo", lambda k: k, 1), ("qgdp", lambda k: (k[1],), -1)],
                     self.ratio["qo"])  # fmt: skip
        xft = self.cells("xft")
        self.put("qe", {(e, r): t for (r, e), t in xft.items()})
        cap = {k for k in self.ratio["qe"] if k[0] in self.capital}
        self.combine(
            "expand", [("qinv", lambda k: (k[1],), 1), ("qe", lambda k: k, -1)], cap
        )

    # --- indices -----------------------------------------------------------------------

    def index(
        self,
        name: str,
        parts: dict[tuple, list[tuple[tuple[float, float], float]]],
        denom: dict[tuple, tuple[float, float]] | None = None,
    ) -> None:
        """Törnqvist index: ``parts[cell] = [((weight pre, weight post), ratio), ...]``;
        the shares are over the sum of the weights, or over ``denom[cell]`` where the
        .tab divides by another total."""
        out = {}
        for k, items in parts.items():
            d = None if denom is None else denom[k]
            if any(w[0] <= 0.0 or w[1] <= 0.0 for w, _ in items) or (
                d and min(d) <= 0.0
            ):
                continue
            out[k] = (1.0, math.exp(_divisia(items, d)))
        self.put(name, out)

    def parts(self, weights: dict, comp: str, out, comp_key=lambda k: k):
        """Group ``weights[k]`` with the ratio of ``comp[comp_key(k)]`` under ``out(k)``."""
        groups: dict[tuple, list] = defaultdict(list)
        for k, w in weights.items():
            x = self.ratio[comp].get(comp_key(k))
            if x is not None and w[0] != 0.0:
                groups[out(k)].append((w, x))
        return groups

    def _indices(self) -> None:
        r = self.ratio
        cr = lambda k: (k[0], k[1])  # noqa: E731
        for name, comp in (("pxw", "pxw"), ("qxw", "qxw")):
            self.index(name + "reg", self.parts(self.vxw, comp, lambda k: (k[1],)))
            self.index(name + "com", self.parts(self.vxw, comp, lambda k: (k[0],)))
            self.index(name + "wld", self.parts(self.vxw, comp, lambda k: ()))
        self.index("pmw", self.parts(self.vcif, "pcif", lambda k: (k[0], k[2])))
        self.index("qmw", self.parts(self.vcif, "qxs", lambda k: (k[0], k[2])))
        for name, comp in (("pmw", "pcif"), ("qmw", "qxs")):
            self.index(name + "reg", self.parts(self.vcif, comp, lambda k: (k[2],)))
            self.index(name + "com", self.parts(self.vcif, comp, lambda k: (k[0],)))
        psw = self.parts(self.vfob, "pfob", lambda k: (k[1],))
        for (c, s), w in self.vst.items():
            if (c, s) in r.get("pds", {}):
                psw[(s,)].append((w, r["pds"][(c, s)]))
        self.index("psw", psw)
        self.index("pdw", self.parts(self.vcif, "pcif", lambda k: (k[2],)))
        # Global net investment (E_pcgdswld, E_globalcgds, E_walras_sup): NETINV(r) =
        # pinv * (kapEnd - kstock), investment net of depreciation; pcgdswld is the
        # NETINV-weighted pinv and globalcgds the rest of walras_sup = its value
        pinv, kend, kst = self.cells("pi"), self.cells("kapEnd"), self.cells("kstock")
        netinv = {
            k: tuple(pinv[k][i] * (kend[k][i] - kst[k][i]) for i in (0, 1))
            for k in kend
        }
        self.put("walras_sup", _sum(netinv, lambda k: ()))
        self.index("pcgdswld", self.parts(netinv, "pinv", lambda k: ()))
        self.combine("globalcgds",
                     [("walras_sup", lambda k: k, 1), ("pcgdswld", lambda k: k, -1)], [()])  # fmt: skip
        self.combine(
            "tot", [("psw", lambda k: k, 1), ("pdw", lambda k: k, -1)], r["psw"]
        )
        self.combine("walraslack",
                     [("walras_sup", lambda k: k, 1), ("walras_dem", lambda k: k, -1)], [()])  # fmt: skip
        yc, yg, rsav = self.cells("yc"), self.cells("yg"), self.cells("rsav")
        self.index("p", {
            k: [(yc[k], r["ppriv"][k]), (yg[k], r["pgov"][k]), (rsav[k], r["psave"][k])]
            for k in r["ppriv"]
        })  # fmt: skip
        # VOW(c,r) = VDB * PW_PM + VXDFOB + VST, PW_PM = VXDFOB / VXDXSB
        vxdfob = _sum(self.vfob, cr)
        vxdxsb = _sum(self.vxsb, cr)
        vow = {}
        for k, vdb in self.vdb.items():
            fob, xsb = vxdfob.get(k, (0.0, 0.0)), vxdxsb.get(k, (0.0, 0.0))
            pw_pm = tuple(f / b if b else 1.0 for f, b in zip(fob, xsb, strict=True))
            vst = self.vst.get(k, (0.0, 0.0))
            vow[k] = tuple(vdb[i] * pw_pm[i] + fob[i] + vst[i] for i in (0, 1))
        self.index("pw", self.parts(vow, "pxw", lambda k: (k[0],)))
        self.index("qow", self.parts(vow, "qc", lambda k: (k[0],)))
        self.combine(
            "valuew", [("pw", lambda k: k, 1), ("qow", lambda k: k, 1)], r["pw"]
        )
        # pwu and qowu sum every agent's purchases, investment included, but divide by
        # VWOU, which leaves investment out (gtapv7.tab, E_pwu, E_qowu): kept as written
        pur = {
            (c, rr, a): w for (rr, c, a), w in self.vpur.items() if a != MARGIN_AGENT
        }
        vwou = _sum({k: w for k, w in pur.items() if k[2] != "inv"}, lambda k: (k[0],))

        def comp_of(k, kind):
            c, rr, a = k
            if a in self.acts:
                return r[f"{kind}fa"].get((c, a, rr))
            if a == "inv" and kind == "p":
                return r["pinv"].get((rr,))
            x = {"hhd": "p", "gov": "g", "inv": "i"}[a]
            return r[f"{kind}{x}a"].get((c, rr))

        for name, kind in (("pwu", "p"), ("qowu", "q")):
            groups: dict[tuple, list] = defaultdict(list)
            for k, w in pur.items():
                x = comp_of(k, kind)
                if x is not None and w[0] != 0.0:
                    groups[(k[0],)].append((w, x))
            self.index(name, groups, vwou)
        # pb(a,r): basic price of output of a, MAKEB-weighted pca
        x = self.unscaled("x", 1)
        mk = {
            (c, a, rr): _mul(p, x[(rr, a, c)])
            for (rr, a, c), p in self.cells("pp_rai").items()
        }
        self.index("pb", self.parts(mk, "pca", lambda k: (k[1], k[2])))
        # pebfactreal(e,r): ENDWMS share-weighted peb, deflated by ppriv
        pf, xf = self.cells("pf"), self.unscaled("xf", 2)
        evfb = {(e, a, rr): _mul(pf[(rr, e, a)], q) for (rr, e, a), q in xf.items()}
        self.index("_pebidx", self.parts(evfb, "peb", lambda k: (k[0], k[2])))
        self.combine("pebfactreal",
                     [("_pebidx", lambda k: k, 1), ("ppriv", lambda k: (k[1],), -1)],
                     [k for k in r["_pebidx"] if k[0] in self.endwms])  # fmt: skip
        del self.pct["_pebidx"]
        self.zero.pop("_pebidx", None)


def _mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return (a[0] * b[0], a[1] * b[1])


def _sum(table: AbcMapping, key: Callable) -> dict[tuple, tuple[float, float]]:
    out: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for k, (a, b) in table.items():
        out[key(k)][0] += a
        out[key(k)][1] += b
    return {k: (a, b) for k, (a, b) in out.items()}


def _add(a: AbcMapping, b: AbcMapping) -> dict[tuple, tuple[float, float]]:
    out = {k: tuple(v) for k, v in a.items()}
    for k, v in b.items():
        x = out.get(k, (0.0, 0.0))
        out[k] = (x[0] + v[0], x[1] + v[1])
    return out


# GEMPACK's EV system (E_yev ... E_qpev): the unknowns of the regional EV shadow solve
EV_VARS = {
    "yev": "regy", "ypev": "yc", "ygev": "yg", "ysaveev": "rsav", "qsaveev": "rsav",
    "upev": "uh", "ugev": "ug", "uelasev": "phi", "ueprivev": "phip",
}  # fmt: skip


def ev_pct(shadow: AbcMapping[str, AbcMapping[tuple, tuple[float, float]]]) -> Pct:
    """GEMPACK's EV variables from the shadow solve of ``regional_ev`` (its ``shadow``
    dict): the shadow level over the level at the reference prices. ``qsaveev`` moves
    as ``ysaveev`` (``psave`` is fixed at the reference), ``qpev`` is the household's
    ``xaa``."""
    out: Pct = {}
    for name, var in EV_VARS.items():
        out[name] = {k: _pct(*t) for k, t in shadow.get(var, {}).items() if t[0] != 0.0}
    out["qpev"] = {
        (c, r): _pct(*t)
        for (r, c, a), t in shadow.get("xaa", {}).items()
        if a == "hhd" and t[0]
    }
    return out


def _pct(pre: float, post: float) -> float:
    return 100.0 * (post / pre - 1.0)


def excluded() -> dict[str, str]:
    """:data:`EXCLUDED` plus every GEMPACK instrument (``gempack_instruments.yaml``):
    the variables ``results()`` does not report, with the reason."""
    from equilibria.templates.gtap.instrument_names import gempack_instruments

    why = "a policy instrument: an input of the run (the shock), not a result"
    out = {name.lower(): why for name in gempack_instruments()}
    return {**out, **EXCLUDED}


_NODES = 64  # Simpson nodes of the Divisia integral


def _divisia(items: list[tuple[tuple[float, float], float]], denom=None) -> float:
    """``ln`` of a Divisia index, ``∫ Σ_i s_i(t) d ln x_i``, along the path where every
    weight moves log-linearly from its level before to its level after (``t`` in
    [0, 1]); ``s_i`` is the weight over the sum of the weights, or over ``denom`` on the
    same kind of path. Simpson's rule on :data:`_NODES` intervals. Two points of the
    path (the trapezoid) would be the Törnqvist index; GEMPACK integrates along the
    model's own path, which the levels do not record, hence the gap the tests bound."""
    logs = [math.log(x) for _, x in items]
    grow = [math.log(w[1] / w[0]) for w, _ in items]

    def shares_dot(t: float) -> float:
        w = [w[0] * math.exp(t * g) for (w, _), g in zip(items, grow, strict=True)]
        tot = sum(w) if denom is None else denom[0] * (denom[1] / denom[0]) ** t
        return sum(wi * lx for wi, lx in zip(w, logs, strict=True)) / tot

    n, h = _NODES, 1.0 / _NODES
    s = shares_dot(0.0) + shares_dot(1.0)
    s += sum((4 if i % 2 else 2) * shares_dot(i * h) for i in range(1, n))
    return s * h / 3.0

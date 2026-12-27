"""GTAP SHOCK block: the shock instruments as fixed Vars.

In GAMS the policy and technology instruments are variables fixed per period
(lambdava, imptx, prdtx, ...; model.gms) or parameters indexed by t (aft): the
shock is `x.fx(...,'shock') = v`, without touching equations. Here each
instrument is a Var that the composer FIXES at its benchmark value and registers
in ``_exogenous_instruments``. The multiperiod builder copies it per period as a
live reference (a fixed Var does not fold into a literal, unlike a Param), and
the driver neither frees nor re-seeds a registered instrument. Applying a shock
is ``shocks.apply_shock(m, {name: {index: pct}})`` (the GEMPACK %).

Only the BODY of the equations reads the instrument; the calibration (shares,
seeds, krat of eq_kstock) still reads the benchmark.
"""

from __future__ import annotations

from typing import Any

from equilibria.blocks.base import Block
from equilibria.blocks.gtap import _derived_params as dp
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.core.variables import Variable

# Component names of each instrument. Single source for the composer,
# build_block_model and the driver.
SHOCK_INSTRUMENTS: tuple[str, ...] = (
    "lambdava",
    "aft",
    "imptx",
    "prdtx_rai",
    "fcttx",
    "dintx_tgt",
    "mintx_tgt",
    "kappaf",
    "exptx",
    "pop",
    "lambdaf",
    "axp",
    "lambdam",
    "lambdamg",
    # The numeraire. The ClosureBlock declares and fixes it (pnum = 1 in each period);
    # registering it lets it move as a shock: eq_pnum ties it to pwfact (GEMPACK's
    # pfactwld) in the shock period. GTAPV7/GTAPUV7 from the book: pnum +10 %.
    "pnum",
)


class ShockBlock(Block):
    """Shock instruments (no equations of their own)."""

    name: str = "GTAP_SHOCK"
    description: str = "GTAP shock instruments as fixed Vars (GAMS x.fx per period)"
    sets: Any = None
    params: Any = None

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["r", "a", "f", "i", "aa", "rp", "m"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        p, s = self.params, self.sets
        byname = {
            d: list(set_manager.get(d)) for d in ("r", "a", "f", "i", "aa", "rp", "m")
        }

        def _instrument(name: str, data: dict, doms: tuple, default: float) -> None:
            variables[name] = Variable(
                name=name,
                value=dp.to_array(data, [byname[d] for d in doms], default),
                domains=doms,
                domain="Reals",
                lower=float("-inf"),
                upper=float("inf"),
            )

        sh = p.shifts
        # avaall -> lambdava(r,a,t) (model.gms:38, :540, :547).
        _instrument("lambdava", dict(sh.lambdava), ("r", "a"), 1.0)
        # qe -> aft(r,fm,t): Parameter indexed by t in GAMS (model.gms:290),
        # xft = aft*(pft/pabs)**etaf (model.gms:1073). The benchmark to calibrate is
        # aft0 (FactorBlock).
        _instrument("aft", dp.aft_data(p, s), ("r", "f"), 0.0)
        # tms -> imptx(r,i,rp,t) (exporter, good, importer), cal.gms:333.
        _instrument("imptx", dp.imptx_data(p, s), ("r", "i", "rp"), 0.0)
        # to -> prdtx(r,a,i,t): effective rate makb/maks - 1 (cal.gms:290-291).
        _instrument("prdtx_rai", dp.prdtx_rai_data(p, s), ("r", "a", "i"), 0.0)
        # tfe -> fcttx(r,fp,a,t) (cal.gms:163); fctts is still a Param.
        _instrument("fcttx", dp.fcttx_data(p, s), ("r", "f", "a"), 0.0)
        # tpdall/tfd -> dintx(r,i,aa,t), which GAMS fixes in iterloop.gms:32. Here
        # dintx is a Var paired with eq_dintxeq; the instrument is its target.
        _instrument(
            "dintx_tgt",
            {
                (r, i, aa): dp._dintx_target(p, s, r, i, aa)
                for r in byname["r"]
                for i in byname["i"]
                for aa in byname["aa"]
            },
            ("r", "i", "aa"),
            0.0,
        )
        # tpmall/tfm -> mintx(r,i,aa,t), same as dintx: Var paired with
        # eq_mintxeq; the instrument is its target.
        _instrument(
            "mintx_tgt",
            {
                (r, i, aa): dp._mintx_target(p, s, r, i, aa)
                for r in byname["r"]
                for i in byname["i"]
                for aa in byname["aa"]
            },
            ("r", "i", "aa"),
            0.0,
        )
        # tinc -> kappaf(r,fp,a,t) (cal.gms:143): power EVFB/EVOS = 1/(1-kappaf).
        _instrument(
            "kappaf",
            {
                (r, f, a): dp._kappaf(p, r, f, a)
                for r in byname["r"]
                for f in byname["f"]
                for a in byname["a"]
            },
            ("r", "f", "a"),
            0.0,
        )
        # txs -> exptx(r,i,rp,t) (exporter, good, importer), cal.gms:316.
        _instrument("exptx", dict(p.taxes.rtxs), ("r", "i", "rp"), 0.0)
        # pop -> pop(r,t), fixed variable in GAMS (cal.gms:233).
        _instrument("pop", {(r,): dp.pop_value(p, r) for r in byname["r"]}, ("r",), 1.0)
        # afeall -> lambdaf(r,fp,a,t) (model.gms:1356).
        _instrument("lambdaf", dict(sh.lambdaf), ("r", "f", "a"), 1.0)
        # aoall -> axp(r,a,t) (model.gms:1341).
        _instrument("axp", dict(sh.axp), ("r", "a"), 1.0)
        # ams -> lambdam(rp,i,r,t) (source, good, destination), model.gms:941/947.
        from equilibria.blocks.gtap.trade_armington_bilateral import _safe

        _instrument(
            "lambdam",
            {
                (e, i, d): max(_safe(p, "lambdam", (e, i, d), 1.0), 1e-12)
                for e in byname["r"]
                for i in byname["i"]
                for d in byname["rp"]
            },
            ("r", "i", "rp"),
            1.0,
        )
        # atd/ats/atf/atm -> lambdamg(m,r,i,rp,t) (margin, source, good, destination):
        # efficiency in margin use, xmgm = amgm*xwmg/lambdamg and
        # pwmg = sum_m amgm*ptmg/lambdamg (model.gms:1000/1007). GAMS declares
        # atd(r,t) (model.gms:206) but no equation uses it.
        _instrument("lambdamg", dp.lambdamg_data(p, s), ("m", "r", "i", "rp"), 1.0)
        return []

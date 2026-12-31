"""How ``check_model`` runs each model: its data, its two shocks, what Walras' law means
in it, and which of its variables are money (``Classes``)."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from equilibria.doctor import model as checks
from equilibria.doctor.dependencies import Check
from equilibria.doctor.model import NUMERAIRE_PCT, Classes, Flight, fly

SHOCK_PCT = 10.0


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


# ── GTAP v7 ────────────────────────────────────────────────────────────────

GTAP = Classes(
    nominal=_names(
        """
        arent facty gdpmp mq_abs_sb mq_abs_ss mq_factr_sb mq_factr_ss mq_factw_sb
        mq_factw_ss mq_gdp_sb p_rai pa pabs pcons pd pe pefob pet pf pfa pfact pft pfy
        pg pgdpmp pi pigbl pm pmcif pmt pnd pp_rai ps psave ptmg pva pwfact pwmg px regy
        rsav savf yc yg yi ytax ytaxTot ytax_ind
        """
    ),
    real=_names(
        """
        chiSave chif dintx kapEnd kstock mintx mq_abs_bs mq_factr_bs mq_factw_bs
        mq_gdp_bs nd phi phip rgdpmp rorc rore rorg uh va x xaa xc xcshr xd xda xds xet
        xf xft xg xg_agg xi xiagg xigbl xma xmgm xmt xp xs xtmg xw xwmg ytaxshr zcons
        """
    ),
)


class _StartCamera:
    """Keeps the system of each solve at its starting point (``"newton_start"``)."""

    def __init__(self) -> None:
        self.at: dict[str, dict[str, Any]] = {}

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        if point == "newton_start":
            # a shock in steps starts more than once: the first is the period's
            self.at.setdefault(str(period), extra)


def gtap(
    data: Any = None,
    closure: Any = None,
    *,
    residual_region: str | None = None,
    shock_steps: Sequence[float] | None = None,
) -> list[Check]:
    """GTAP v7. ``closure`` defaults to the standard one with GEMPACK's unit
    elasticities, ``residual_region`` to the last region; ``shock_steps`` solves the
    tariff shock in steps."""
    from equilibria.gtap import (
        GTAP as Template,
    )
    from equilibria.gtap import (
        ClosureConfig,
        Exercise,
        gtap_static,
        load,
        shock,
    )

    params = load(data or "nus333") if _is_source(data) else data
    closure = closure or ClosureConfig.gtap_default(unit_sigma="gempack")

    def run(cells: Any, steps: Sequence[float] | None) -> tuple[Any, _StartCamera]:
        camera = _StartCamera()
        template = Template(
            params, closure, residual_region=residual_region, backend="family"
        )
        recipe = gtap_static("gtap", solve_check=True, shock_steps=steps)
        return fly(Exercise(template, recipe, shock=cells, camera=camera)), camera

    tariffs = {(i, r): SHOCK_PCT for i in params.sets.i for r in params.sets.r}
    ran, camera = run(shock({"tm": tariffs}, params, closure), shock_steps)
    m, start = ran.model, camera.at["check"]
    names = [n for n in m.var_names() if n != "walras"]
    out = [
        checks.calibration(
            ran,
            start["residual"],
            {n: m.values(n, "base") for n in names},
            {n: m.values(n, "check") for n in names},
            row=start["row"],
        ),
        checks.solution(
            ran, TARIFFS, "solve it in steps: check_model('gtap', data, shock_steps=(0.5, 1.0))"
        ),
        checks.walras(
            ran,
            "the market left out clears",
            lambda: (
                m.value("walras", (), "shock"),
                sum(m.values("regy", "shock").values()),
            ),
        ),
    ]  # fmt: skip
    ran, camera = run({"pnum": {(): NUMERAIRE_PCT}}, None)
    before, after = {}, {}
    if ran.unsolved("check", "shock") is None:
        before, after = _unknowns(ran.model, camera.at["shock"]["unknowns"])
    return [*out, checks.homogeneity(ran, before, after, GTAP)]


TARIFFS = f"tariffs +{SHOCK_PCT:g} %"


def _unknowns(m: Any, columns: frozenset[str]) -> tuple[dict, dict]:
    """The levels of the shock's unknowns, in the check and in the shock."""
    by_var: dict[str, set[str]] = {}
    for column in columns:
        by_var.setdefault(column.split("[", 1)[0], set()).add(column)
    by_var.pop("walras", None)  # zero before and after: it has no ratio
    before, after = {}, {}
    for var, mine in by_var.items():
        old, new = m.values(var, "check"), m.values(var, "shock")
        free = [k for k in old if f"{var}[{','.join((*k, 'shock'))}]" in mine]
        before[var] = {k: old[k] for k in free}
        after[var] = {k: new[k] for k in free}
    return before, after


def _is_source(data: Any) -> bool:
    return data is None or isinstance(data, (str, Path))


# ── GTAP 6.2 and GTAPCOUR ──────────────────────────────────────────────────

_GTAP6_NOMINAL = _names(
    """
    FY PCGDS PCIF PET PFOB PFS PFT PGS PGT PIMT PM PMES PMS PPRIV PPS PPT PS PSAVE PT
    PTRANS RENTAL SAVE TEX TFU TGC TIM TINC TIU TOUT TPC Y YG YP
    """
)
# the second group is only free under some closures: powers of taxes, shifters, slacks
_GTAP6_REAL = _names(
    """
    ATMFSD CDEMM CDES CDET CONSHR ETA GCGDS KB KE KSVCES LAMF PFACTREAL QCGDS QDS QET
    QFS QFT QGS QGT QIMT QO QOES QPS QPT QSAVE QST QTM QTMFSD QXS RORC RORE RORG U UG UP

    AFALL AFCOM AFEALL AFECOM AFEREG AFESEC AFREG AFSEC AMS AOALL AOREG AOSEC ATD ATF
    ATM ATS AU AVAREG AVASEC CGDSLACK DPGOV DPPRIV DPSAVE ENDWSLACK INCOMESLACK POP
    PROFITSLACK PSAVESLACK TM TMS TO TP TRADSLACK TX TXS
    """
)
GTAP6 = Classes(_GTAP6_NOMINAL, _GTAP6_REAL)
GTAPCOUR = Classes(
    _GTAP6_NOMINAL,
    _GTAP6_REAL
    | _names(
        """
        AC_MARKUP CDR CV DELAST DEL_TTAXR ENTRYSLACK FIRMS MC_MARKUP MKUPSLACK OSCALE
        QOF SCALE ZETA
        """
    ),
)


def gtap6(data: Any = None, closure: Any = None) -> list[Check]:
    """GTAP 6.2; ``closure`` defaults to the standard one."""
    from equilibria.gtap6 import GTAP6 as template
    from equilibria.gtap6 import ClosureConfig, gtap6_path, load, shock

    data = load(data or "gtap6_3x3") if _is_source(data) else data
    closure = closure or ClosureConfig.std()
    return _gtap6_family(template, gtap6_path, shock, data, closure, GTAP6)


def gtapcour(data: Any = None, closure: Any = None) -> list[Check]:
    """GTAPCOUR; ``closure`` defaults to free entry with no rationalization."""
    from equilibria.gtapcour import GTAPCOUR as template
    from equilibria.gtapcour import ClosureConfig, gtapcour_path, load, shock

    data = load(data or "gtapcour_28x3") if _is_source(data) else data
    closure = closure or ClosureConfig.enfenr()
    return _gtap6_family(template, gtapcour_path, shock, data, closure, GTAPCOUR)


def _gtap6_family(
    template: Any, path: Any, shock: Any, data: Any, closure: Any, classes: Classes
) -> list[Check]:
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap6.reports import read_state

    def run(cells: Any) -> tuple[Any, Any]:
        built = template(dataset=data, closure=closure, backend="family")
        return built, fly(Exercise(built, path(steps=1), shock=cells))

    sets = data.sets()
    tariffs = {(i, r): SHOCK_PCT for i in sets["TRAD_COMM"] for r in sets["REG"]}
    built, ran = run(shock({"tm": tariffs}, data, closure))

    def gap() -> tuple[float, float]:
        s = read_state(ran.model, ran.last, built.calibration())
        return float(s.save.sum() - s.globinv), float(s.income.sum())

    out = _static(ran, TARIFFS, "world saving equals world net investment", gap)
    _, ran = run({"PFACTWLD": {(): NUMERAIRE_PCT}})
    before, after = _around_numeraire(ran)
    # what is sold in no quantity has no price: its cell keeps its start value
    if before:
        sold = ran.model.values("QFT", "base")
        before["PFT"] = {k: v for k, v in before["PFT"].items() if sold[k]}
    return [*out, checks.homogeneity(ran, before, after, classes)]


def _static(
    ran: Any, shock: str, law: str, gap: Callable[[], tuple[float, float]]
) -> list[Check]:
    """Calibration, solution and Walras of a model whose recipe is base, check and
    the shock, and whose backend measures the base's equations. If the recipe stopped,
    nothing was measured."""
    solution = checks.solution(ran, shock)
    if ran.error is not None:
        return [solution]
    m = ran.model
    base, check = checks.levels(m, "base"), checks.levels(m, "check")
    for table in (base, check):
        table.pop("WALRAS", None)
    return [
        checks.calibration(ran, ran.residual("base"), base, check),
        solution,
        checks.walras(ran, law, gap),
    ]


def _around_numeraire(ran: Any) -> tuple[dict, dict]:
    if ran.unsolved("check", ran.last) is not None:
        return {}, {}
    return checks.levels(ran.model, "check"), checks.levels(ran.model, ran.last)


# ── simple_open (stdcge) ───────────────────────────────────────────────────

SIMPLE_OPEN = Classes(
    nominal=_names("EPS PD PE PM PQ PVA PZ SG SP TD TM TZ WF"),
    real=_names("D E FD M Q UU VA XG XI XP XV Z"),
)


def simple_open(data: Any = None, closure: Any = None) -> list[Check]:
    """Hosoe's standard model. ``data``: a SAM file, or a folder with ``sam.csv`` and
    ``closure.yaml`` (which names the numeraire)."""
    from equilibria import sources
    from equilibria.blocks.equilibrium import Numeraire
    from equilibria.core.exercise import Exercise
    from equilibria.core.symbolic_equations import SymbolicEquation
    from equilibria.templates.simple_open.template import SimpleOpenEconomy

    _no_closure("simple_open", closure)
    given: dict[str, Any] = {}
    if data is not None:
        path = sources.dataset_dir(data) if sources.has_dataset(str(data)) else data
        path = Path(path)
        path = path / "sam.csv" if path.is_dir() else path
        if not path.is_file():
            raise FileNotFoundError(f"simple_open: no SAM at {path}")
        given = {"sam_path": path}
    template = SimpleOpenEconomy(backend="family", **given)
    factor = 1.0 + NUMERAIRE_PCT / 100.0

    class Raised(Numeraire):
        """The numeraire's price is a constant of its equation, not an instrument."""

        def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
            from equilibria.blocks._levels import eq

            num = self.numeraire
            super().setup(set_manager, parameters, variables)
            return [eq("eq_num", (), lambda m, idx: m.WF[num] == factor)]

    rates = template.calibration().values["tau_m"]
    power = 1.0 + SHOCK_PCT / 100.0
    raised = {
        i: float((1.0 + t) * power - 1.0)
        for i, t in zip(template.calibration().goods, rates, strict=True)
    }
    ran = fly(Exercise(template, shock={"tau_m": raised}))
    m = ran.model

    def gap() -> tuple[float, float]:
        endowment = m.values("FD", ran.last)
        wages = m.values("WF", ran.last)
        income = sum(wages[(f,)] * q for (f, _), q in endowment.items())
        # WALRAS is the numeraire factor's excess supply, a quantity
        price = wages[(template.numeraire_factor(),)]
        return price * m.value("WALRAS", (), ran.last), income

    out = _static(ran, TARIFFS, "the numeraire factor's market clears", gap)
    # the numeraire is raised in every period of a second run, so the two checks compare
    up = fly(
        Exercise(template, overwrite=(Raised(numeraire=template.numeraire_factor()),))
    )
    before, after = {}, {}
    if up.unsolved("check") is None:
        before, after = checks.levels(m, "check"), checks.levels(up.model, "check")
        before.pop("WALRAS")
    return [*out, checks.homogeneity(up, before, after, SIMPLE_OPEN)]


# ── SIMPLE (Horridge and Pearson) ──────────────────────────────────────────

HORRIDGE_SIMPLE = Classes(
    nominal=_names("GDPEXP GDPINC P PA PT WTOT"),
    real=_names("AFAC BTOGDP FFAC FFAC_I FQEXP FTOT LAM X XDEM XEXP XFAC_I XGDP XT"),
)


def horridge_simple(data: Any = None, closure: Any = None) -> list[Check]:
    """Horridge and Pearson's SIMPLE, on Pyomo (it has no JAX backend). ``closure``:
    ``"fixcap"`` (default) or ``"mobcap"``."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.horridge_simple.data import load_simple
    from equilibria.templates.horridge_simple.template import HorridgeSimple

    def run(cells: Any) -> tuple[Any, Any]:
        template = HorridgeSimple(
            dataset=str(data or "horridge_simple"), closure=closure or "fixcap"
        )
        return template, fly(Exercise(template, shock=cells))

    coms = load_simple(str(data or "horridge_simple")).coms
    _, ran = run({"PFIMP": {(c,): SHOCK_PCT for c in coms}})
    m = ran.model

    def gap() -> tuple[float, float]:
        income = m.value("GDPINC", (), ran.last)
        return m.value("GDPEXP", (), ran.last) - income, income

    law = "GDP by expenditure equals GDP by income"
    out = _static(ran, f"import prices +{SHOCK_PCT:g} %", law, gap)
    _, ran = run({"PHI": {(): NUMERAIRE_PCT}})
    return [*out, checks.homogeneity(ran, *_around_numeraire(ran), HORRIDGE_SIMPLE)]


# ── MANAGE ─────────────────────────────────────────────────────────────────


def manage(data: Any = None, closure: Any = None) -> list[Check]:
    """MANAGE-WB: a tariff shock one year ahead, on Pyomo and on JAX, and, when the data
    have more years, an emission target over two of them. It is dynamic, so two of the
    four do not apply as they stand."""
    from equilibria.manage import (
        MANAGE,
        Change,
        ClosureConfig,
        Exercise,
        Shock,
        cells_over,
        load,
        manage_shock_year,
        shock,
    )
    from equilibria.templates.manage.run_checks import walras_gap

    data = load(data or "gha_gtap9") if _is_source(data) else data
    policy = Shock("tariffs", (Change("tImp", cells_over("iImp"), scale=1.1),), steps=3)
    closure = (closure or ClosureConfig.baseline()).holding(policy, data)

    def run(backend: Any) -> Flight:
        return fly(
            Exercise(
                MANAGE(dataset=data, closure=closure, backend=backend),
                manage_shock_year(steps=policy.steps),
                shock=shock(policy, data, closure),
            )
        )

    ran = run("pyomo")
    return [
        checks.not_measured(
            "calibration",
            "the base year is not a solution of the next year's equations, which add "
            "capital, debt and population to last year's",
        ),
        checks.solution(ran, "tariff rates x1.1"),
        checks.walras(
            ran,
            "the balance left out holds",
            lambda: (
                walras_gap(ran.model, ran.last),
                ran.model.value("gdpmp", (), ran.last),
            ),
        ),
        checks.not_measured(
            "homogeneity", "last year's debts are fixed amounts of money"
        ),
        _manage_backends(ran, run),
        _manage_years(data),
    ]


def _manage_backends(ran: Flight, run: Callable[[Any], Flight]) -> Check:
    """The same shock on JAX: MANAGE's equations can hold at more than one point, and
    the two backends walk to theirs by different ways."""
    if importlib.util.find_spec("jax") is None:
        return checks.not_measured(
            "backends", 'JAX is not installed (pip install "equilibria[family]")'
        )
    return checks.same_point(ran, run("family"), "Pyomo and JAX", skip={"walras"})


def _manage_years(data: Any) -> Check:
    """Two years in a row, with the closure that changes the most: real GDP free and
    the emission tax found."""
    from equilibria.manage import MANAGE, target_exercise

    if len(data.years) < 3:
        return checks.not_measured(
            "years",
            "these data have one solved year; equilibria doctor manage gha_gtap9_years "
            "looks at several",
        )
    last = data.years[2]
    ran = fly(target_exercise(0.10, last, MANAGE(dataset=data)))
    return checks.every_year(ran, f"emission target to {last}")


def _no_closure(model: str, closure: Any) -> None:
    if closure is not None:
        raise ValueError(f"{model} has no closure to choose")


CASES: dict[str, Callable[..., list[Check]]] = {
    "gtap": gtap,
    "gtap6": gtap6,
    "gtapcour": gtapcour,
    "simple_open": simple_open,
    "horridge_simple": horridge_simple,
    "manage": manage,
}


def check_model(
    model: str, data: Any = None, closure: Any = None, **options: Any
) -> list[Check]:
    """The four checks of ``model`` (a name of ``CASES``) on ``data``: a name or folder
    its ``load`` takes, or what it returned; ``None`` for the dataset shipped with it.
    ``options`` go to the model's own function here."""
    if model not in CASES:
        raise ValueError(f"no model {model!r}: choose one of {', '.join(CASES)}")
    return CASES[model](data, closure, **options)

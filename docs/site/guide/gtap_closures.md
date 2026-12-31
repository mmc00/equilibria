# GTAP closures: the usual ones and how to write each

A closure says which variables the model takes as given (exogenous) and which
it solves for (endogenous). The same shock gives different answers under
different closures, so a GTAP result always comes with its closure. This page
shows the closures most used in GTAP papers and simulations, what each one
assumes, how GEMPACK writes it (the `swap` of the `.cmf` or `.exp` file) and how
equilibria writes it.

Every example runs on the Burfisher `nus333` database (2 regions, `USA` and
`ROW`, by 3 sectors) and is run by the documentation tests. The shock of the
first three is the one of the {doc}`gtap_quickstart`: +10 % on the tariff power
of the `USA` to `ROW` route for `MFG`.

| Case | What it assumes | In equilibria |
|---|---|---|
| Default | Free trade balance, investment by the rate of return | `ClosureConfig.gtap_default()` |
| Fixed trade balance | Foreign savings do not change | `gtap_default(savf_flag="capFix")` |
| Fixed investment shares | Each region keeps its share of world net investment | `gtap_default(savf_flag="capShrFix")` |
| Sluggish capital | Capital moves only partly between sectors | `load("nus333", prm="sluggishk.prm")` |
| Unemployment | The real wage is fixed and employment adjusts | `ClosureConfig.unemp`, as Burfisher TBL65B |
| Shadow tax of a regulation | A tax adjusts to reach a quantity | `@overwrite` with `b.target`, as TBL94 |
| Baseline with a given GDP | Productivity adjusts to reach a GDP | `@overwrite` with `b.target`, as ME9A |

```{note}
These examples run on the Pyomo backend (the default) and on the family (JAX)
backend (`GTAP(..., backend="family")`): `capFlex` takes its `risk` from the
data as GAMS does (`cal.gms`), with no GAMS GDX, and the shock can go in steps
or as one Johansen step. All 37 Burfisher exercises of
`scripts/gtap/run_burfisher.py` and the four `@overwrite` notebooks (TBL65B,
ME3C, TBL94, ME9A) give the same numbers on both backends. Under `@overwrite`
the family backend writes no cache files (records, pairings, compiled programs):
the hooks change the equations. A hook rule that needs `exp`, `log` or `sqrt`
takes them from `equilibria.blocks.gtap.overwrite`, which work on both backends. The
regional EV of `results()` is the same on both backends (family solves the household
block on its own arrays, without the Pyomo model).
```

## Default: RunGTAP's standard closure

RunGTAP's default closure (the Burfisher `.cmf` has no `swap`): the trade
balance is free, regional investment follows its rate of return so that
expected returns move together (`savf_flag="capFlex"`), and endowments, taxes
and technology are the model's instruments, fixed unless the shock moves them.
How mobile each endowment is between sectors comes from the data, not from the
closure (see "Sluggish capital" below): with `nus333`'s `default.prm` land,
labour and capital are all mobile. It is the closure equilibria
reproduces at 100 % against GEMPACK on the Burfisher exercises.

```python
from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static, load, results

params = load("nus333")
SHOCK = {"imptx": {("USA", "MFG", "ROW"): 10.0}}


def run(closure, shock=SHOCK, params=params, **recipe):
    ex = Exercise(
        GTAP(params, closure, residual_region="ROW"),
        gtap_static("gtap", solve_check=True, **recipe),
        shock=shock,
    )
    codes = ex.run()
    assert codes["shock"]["code"] == "optimal", codes
    return ex


default = results(run(ClosureConfig.gtap_default()))
print(default)
#            EV      qgdp    exports    imports
# REG
# USA -0.124377 -0.059303 -11.346026 -13.811995
# ROW  0.105939 -0.015694  -1.045309  -0.013728
```

`gtap_default(**changes)` takes any field of the closure on top, and checks it
as the constructor does: a field that does not exist, or a value that is not
allowed, raises an error.

An elasticity of exactly 1 (usual for government demand, `ESUBG`, and transport
margins, `ESUBS`) is Cobb-Douglas here, as in GEMPACK. The GAMS model of 2018 solves
it at 1.01 instead. To compare with it, pass `gtap_default(unit_sigma="gams")`.
`ClosureConfig()` with no arguments also uses 1.01.

## Fixed trade balance

Foreign savings (the capital account, and so the trade balance) stay at their
base value in real terms, and investment adjusts to the savings available.
It is the usual choice for a short-run trade policy study. The household's
saving share stays fixed, as in GEMPACK's standard closure (`dpsave`
exogenous). Do not read it as the GEMPACK swap `dpsave(r) = del_tbalry(r)`:
that swap frees the saving share and fixes the trade balance as a share of
world income, a different closure that equilibria does not have yet
(`docs/archive/findings/gempack_fixture_closure_mislabeled_2026-08-02.md`).

```python
fixed = results(run(ClosureConfig.gtap_default(savf_flag="capFix")))
print(fixed)
#            EV      qgdp    exports    imports
# REG
# USA -0.107922 -0.047647 -14.878548 -12.070404
# ROW  0.088531 -0.023898  -0.568438  -0.186936
```

The savings closure is `savf_flag`:

| `savf_flag` | What it fixes |
|---|---|
| `capFlex` (default of `gtap_default`) | Nothing in the capital account: expected rates of return move together across regions (`risk * rore = rorg`) |
| `capFix` | Foreign savings in real terms (`savf = pigbl * savf_bar`), except in the residual region. This is GAMS's closure; GEMPACK has none like it (its `RORDELTA = 0` is `capShrFix`) |
| `capSFix` | Foreign savings as a share of regional income (`chif`), except in the residual region |
| `capFixDp` | Foreign savings as with `capFix`, and the household's saving share (`dpsave`, `betas`) becomes endogenous. Not validated: against the `dpsave = del_tbalry` GEMPACK run it matches 34 % (the saving share runs away), because that swap also fixes `del_tbalry`, which the model has no equation for. Do not use it for results |
| `capShrFix` | Each region's share of world net investment (GAMS's `chiInv`), at its value in the data. It is GEMPACK's `RORDELTA = 0` |

### Fixed investment shares: GEMPACK's `RORDELTA = 0`

GTAP offers two rules to divide world investment, and the parameter `RORDELTA` of the
`.prm` file picks one. With `1`, the default, investment goes where the expected return
rises. With `0`, returns do not count: if a region had 20 % of world net investment, it
keeps 20 % of whatever the world invests after the shock. In equilibria the rule is a
closure, not a parameter of the file:

```python
shares = results(run(ClosureConfig.gtap_default(savf_flag="capShrFix")))
print(shares)
#            EV      qgdp    exports    imports
# REG
# USA -0.111440 -0.050147 -14.137466 -12.443999
# ROW  0.092248 -0.022174  -0.669817  -0.150628
```

It differs from `capFix`: there the money that enters each region stays put, here the
region's part of the investment does. So the results differ too. With +10 % on every
tariff of the 3x3 base, the EV of the USA is -2,053 US$ million with `capShrFix` and with
GEMPACK, and -296 with `capFix`. The residual region does not matter in either of the two.

It was checked against GEMPACK on the five bases that have a record of it (3x3 to 15x10,
+10 % on every tariff) and against GAMS on four `nus333` shocks: a tariff, labour, a
technology and an output tax. It runs on Pyomo and on JAX.

## Sluggish capital

Capital moves only partly between sectors, so its return differs by sector: a
short to medium run view. In GTAP the mobility of each endowment is a
parameter, the elasticity of transformation `ETRAE` of the `.prm` file, not a
swap: `0` is a mobile endowment, a negative value a sluggish one. `nus333` ships
`sluggishk.prm` (capital at `-0.2`) and `sectorspecifick.prm` (capital almost
fixed in each sector), and `load` picks one with `prm=`:

```python
sluggish = results(run(ClosureConfig.gtap_default(), params=load("nus333", prm="sluggishk.prm")))
print(sluggish)
#            EV      qgdp    exports    imports
# REG
# USA -0.122739 -0.056339 -11.607156 -13.742795
# ROW  0.103322 -0.019257  -1.038503  -0.046633
```

The closure's `capital_mobility` field is not read by the block model: the
elasticities file decides.

## Unemployment: a fixed real wage

The real wage of labour in `USA` is fixed and employment adjusts, a Keynesian
short-run closure. Burfisher's `TBL65B.EXP` swaps `qe("LABOR","USA")` for
`pebfactreal("LABOR","USA")` and cuts the production tax of `MFG` in `USA`. In
equilibria it is a closure with a name, `ClosureConfig.unemp`, on top of the
default one: in the shock period labour supply `aft[USA,LABOR]` becomes endogenous
and a new row fixes the wage against a Törnqvist index of household prices. One
unknown freed, one row added: the system stays square. Base and check keep the
standard closure. `shock` takes the cut in GEMPACK's names.

```python
from equilibria.gtap import shock

unemp = ClosureConfig.unemp({"LABOR": ["USA"]})
steps = {"mute_welfare": True, "shock_steps": (0.25, 0.5, 0.75, 1.0)}
ex = run(unemp, shock=shock({"to": {("MFG", "MFG", "USA"): -10.9414}}, params, unemp), **steps)
print(results(ex).tables["qes"].loc[("LABOR", slice(None), "USA")])  # employment moves
#             pct
# ACTS
# AGR    9.038972
# MFG   39.091841
# SER   38.924012
```

`shock_steps` solves the shock in fractions, each from the one before. Without it the shock
is solved in one go; on JAX, if that does not converge, a warning says so and it is tried
again in steps of 0.5. A step that does not converge is halved, down to 0.0625. For a large
shock, set the steps yourself.

If it still does not solve, a warning says how much of the shock was solved, where the solver
got stuck and what to try; `ex.codes["shock"]["why"]` keeps the text. The place decides the
advice:

| Stuck on | What it may mean | What to try |
|---|---|---|
| The whole economy of a country | With `capFlex`, a country that lives on foreign saving may have no solution for the full shock | `savf_flag="capFix"` (another assumption, so another question), a smaller shock, or the country grouped with others |
| One commodity | Imports that replace each other very easily (gas), or a producer of a few dollars | Shorter steps, the commodity grouped with another, or `load(..., drop_below=0.1)` |
| Nothing clear | The numbers do not tell | A smaller shock or shorter steps |

It says where to look. It does not prove the cause.

`unemp` writes, for one run, the two `@overwrite` hooks below (the form any closure
with no name still takes): `aft` endogenous in the `ShockBlock` and the wage row in
the `ClosureBlock`. A factor can be unemployed in several regions
(`{"LABOR": ["USA", "ROW"]}`), and several factors at once. Under it the family
backend writes no cache files, as under any `@overwrite`.

```python
from pyomo.environ import value

from equilibria.blocks.gtap import ClosureBlock, ShockBlock, ppriv_tornqvist
from equilibria.gtap import overwrite


@overwrite(ShockBlock, period="shock")
def unemployment(b):
    b.endogenous("aft", ("USA", "LABOR"))


@overwrite(ClosureBlock, period="shock")
def real_wage(b):
    # When the row is built, value(...) is the base level (a constant).
    b.equation(
        "eq_wreal",
        ("USA", "LABOR"),
        lambda m, r, f: m.pft[r, f] == value(m.pft[r, f]) * ppriv_tornqvist(m, r),
    )


overwrite.clear()  # this page only shows them: unemp registers its own
```

## The shadow tax of a regulation

A regulation cuts the output of `MFG` in `USA` by 1 %, and the model finds the
production tax that has the same effect. Burfisher's `TBL94.EXP` swaps
`qca("MFG","MFG","USA")` for `to("MFG","MFG","USA")` and shocks `qca = -1`. In
equilibria the tax becomes endogenous and `b.target` declares the target: a new
variable `qca_target`, fixed at 1, and the row `x[shock] = qca_target * x[check]`.
The shock then moves the target, in % as any instrument.

```python
CELL = ("USA", "MFG", "MFG")
overwrite.clear()


@overwrite(ShockBlock, period="shock")
def regulation(b):
    b.endogenous("prdtx_rai", CELL)
    b.target(
        "qca_target",
        CELL,
        quantity=lambda m, r, a, i: m.x[r, a, i],
        domains=("r", "a", "i"),
    )


ex = run(ClosureConfig.gtap_default(), shock={"qca_target": {CELL: -1.0}}, **steps)
overwrite.clear()
m = ex.model.pyomo
print(value(m.prdtx_rai[(*CELL, "shock")]))  # the shadow tax rate
# 0.0333...
```

## A baseline with a given GDP

A 2010 to 2050 baseline: population, endowments and real GDP grow by given
amounts and productivity adjusts to deliver that GDP. Burfisher's `ME9A.EXP`
swaps `qgdp(REG)` for `aoreg(REG)` and uses the elasticities of
`climatechange.prm`. In equilibria productivity `axp` becomes endogenous in
every activity, `b.target` fixes real GDP, and a `ClosureBlock` row keeps the
productivity change equal across the activities of a region, as `aoreg` does.
With `unit_sigma="gams"` this one matches GAMS; against GEMPACK it is within 0.77 % (GEMPACK's own log
rates many of its ME9A results to 2 figures).

```python
REGS, ACTS = ("USA", "ROW"), ("AGR", "MFG", "SER")
overwrite.clear()


@overwrite(ShockBlock, period="shock")
def baseline(b):
    for r in REGS:
        for a in ACTS:
            b.endogenous("axp", (r, a))
        b.target("gdp_target", (r,), quantity=lambda m, r: m.rgdpmp[r], domains=("r",))


@overwrite(ClosureBlock, period="shock")
def uniform_productivity(b):
    for r in REGS:
        for a in ("MFG", "SER"):
            b.equation(
                "eq_aoreg",
                (r, a),
                lambda m, r, a: m.axp[r, a] / value(m.axp[r, a])
                == m.axp[r, "AGR"] / value(m.axp[r, "AGR"]),
                domains=("r", "a"),
            )


ME9A = {
    "gdp_target": {("USA",): 109.6, ("ROW",): 284.5},
    "pop": {("USA",): 32.3, ("ROW",): 37.3},
    "aft": {
        ("USA", "LABOR"): 24.1, ("ROW", "LABOR"): 38.4,
        ("USA", "CAPITAL"): 60.6, ("ROW", "CAPITAL"): 213.1,
        ("USA", "LAND"): -0.93, ("ROW", "LAND"): 4.4,
    },
}
ex = run(
    ClosureConfig.gtap_default(),
    shock=ME9A,
    params=load("nus333", prm="climatechange.prm"),
    **steps,
)
overwrite.clear()
print(results(ex).tables["qgdp"])  # the target: +109.6 % and +284.5 %
#        pct
# REG
# USA  109.6
# ROW  284.5
```

## To be added

- **Fiscal neutrality** (a tax that adjusts to keep the government's revenue):
  common in the literature, but the repository has no validated example yet,
  so this page shows no code for it.

## Sources

- Burfisher, M. E., *Introduction to Computable General Equilibrium Models*,
  3rd ed., Cambridge University Press: the exercises TBL65B, TBL94 and ME9A
  and their `.exp` files (`data/gtap7/nus333/`).
- Yuan, Z. and Burfisher, M. E. (2021), USITC working paper on GTAP closures.
- The GTAP Models pages of the Center for Global Trade Analysis, Purdue
  University (the standard closure of GTAP v7).
- McDougall, R., "GE mechanisms" (GTAP, the economics behind the standard
  closures).
- The WTO study of trade balance closures in GTAP.

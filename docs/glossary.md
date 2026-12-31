# equilibria

equilibria builds computable general equilibrium (CGE) models in Python from
reusable blocks and checks them against their reference implementations in GAMS
and GEMPACK. This glossary fixes the words the code, specs and ADRs use.

## Model structure

**Block**:
A self-contained piece of a model that requires its sets and declares its
parameters, variables and equations for a single period, and lists the
variables it reads from other blocks.
_Avoid_: module, component

**Template**:
A complete model of a known type (GTAP, PEP, simple open economy): which blocks
it has, the order they are built in, its default closure, its default recipe,
and its data, which it is created with (ADR-0011). GTAP is assembled from
blocks; PEP is still written as a monolith and a Pyomo rebuild.
_Avoid_: model type, preset

**Monolith**:
A template's single-file implementation that writes every equation in one place;
a starting point, and what a parity gate may check against an oracle, until the
blocks replace it.
GTAP's was `gtap_model_equations.py`, deleted in December 2026: comments in
`blocks/gtap/` that cite its lines refer to the tag `v1.0.1`.
_Avoid_: legacy model, old model

**SP**:
The single-period model, built from the blocks with no time index; the
multi-period model is a copy of it per period.
_Avoid_: single model, static model

**Driver**:
The code that flies a recipe: for each period it runs the steps before the
solve, solves with the period's strategy and solver, runs the steps after, and
freezes the period. It knows no model, shock or closure (ADR-0011).
_Avoid_: runner, solver loop

**Recipe**:
What a run does with a model: the periods in order, each with a period kind,
and for each kind the steps before and after the solve, the solve strategy and
the solver. It builds and solves nothing itself (ADR-0011).
_Avoid_: pipeline, procedure

**Period kind**:
What a period is for, so a recipe can name its steps once: `calibrate` (GTAP
`base`), `replicate` (GTAP `check`), `shock` (GTAP `shock`, PEP `sim1`) or
`step` (one year of a recursive dynamic model).
_Avoid_: period type, phase

**Step**:
A small function with one job that a recipe runs before or after a period's
solve; it changes the model in place and returns nothing.
_Avoid_: stage, action

**Camera**:
Something a run calls at named points to look at its model: the driver shoots
`start`, `prepared` and `solved` in every period and `final` at the end, and a
solver may shoot its own points (`core/camera.py`). A run without one is
unchanged. The photo camera and the prep snapshot are cameras.
_Avoid_: hook, probe, capture

**Photo**:
A Pyomo run of one dataset and closure saved under
`data/gtap7/<dataset>/equilibria_pyomo-photo_<closure>/`, which the JAX tests
compare against instead of solving Pyomo. Retaken with
`scripts/family/regen_photos.py`.
_Avoid_: fixture, golden

**Prep snapshot**:
The hash of every Pyomo component before each solve and at the end of a run
with no solver, saved as `equilibria_prep_snapshot/prep_snapshot.json`: a test
then names each component a change moved, and in which call.
_Avoid_: period snapshot

**CDE**:
Constant difference of elasticities, the household demand system of GTAP and
MANAGE: the shares of the consumption bundles move with income and prices through
a utility level that solves one implicit equation. MANAGE splits it into rows
(`e_cdeInt`, `e_uh`).
_Avoid_: LES, AIDS (other demand systems)

**Cournot oligopoly**:
Firms of a (sector, region) cell that each choose output, taking the others'
response as given (the conjectural variation). With a fixed cost per firm they
price over average cost by a markup; with free entry the number of firms
adjusts. GTAPCOUR's block is `Cournot` (`equilibria.blocks.competition`).
_Avoid_: monopolistic competition (a different market form)

**Conjectural variation**:
How much a Cournot firm believes total output of its cell moves when its own
output moves. In GTAPCOUR it is `CV`, with `CV FIRMS = CV0`: it falls as
firms enter.
_Avoid_: reaction coefficient

**Markup**:
Price over cost in a Cournot cell: over marginal cost (`MC_MARKUP`, the
Lerner markup `1/(1 - CV/ε)`, with `ε` the perceived demand elasticity) or
over average cost (`AC_MARKUP`, held at its base under free entry).
_Avoid_: margin (a trade margin is something else)

**CDR**:
Cost disadvantage ratio: the fixed cost's share of average cost,
`1 - MC/AC = SCALE/(1 + SCALE)` with `SCALE` the fixed cost over the variable
cost. It falls as output per firm grows (increasing returns).
_Avoid_: scale elasticity

**Nest table**:
The data that gives a CES tree: for each child, its parent, its share and the
elasticity of each parent. A block reads the tree from it, so a wrong row moves
the numbers and fails no solve (`CESTree`; ADR-0013).
_Avoid_: tree file

**Solve units**:
The scale GAMS solves a model in (MANAGE: GDP = 1e5), which is not the scale of
its reported GDX. Python solves in the same units, and every comparison converts.
_Avoid_: scaled units

**Sample base** (equations):
The small dataset the printed equations are read on: `nus333` where every activity makes every
good and uses every factor, so that a formula read in one cell holds in all of them.
_Avoid_: toy data, example data

**Case** (of a printed equation):
A form an equation takes under a condition on the data, such as an elasticity equal to 1.
_Avoid_: variant, branch

## Closures and shocks

**Closure**:
The choice of which variables are exogenous and which are endogenous, including
the numeraire and the factor-market rules, that makes the model square.
_Avoid_: model setup, configuration

**Numeraire**:
The price fixed to anchor the price level (`pnum` in GTAP, the exchange rate `e`
in PEP).
_Avoid_: base price, anchor

**Instrument**:
An exogenous policy or technology variable of the shock block, fixed in every
period, that a shock moves.
_Avoid_: shock variable, lever

**Shock**:
The change of one or more instrument cells in the shock period relative to the
check period, written as the GEMPACK percentage.
_Avoid_: experiment, perturbation

**Exercise**:
One simulation, usually one notebook: a template, a recipe, a shock and the
exercise's own `@overwrite` blocks, run with `Exercise(...).run()`. It gets its
own copy of the built model, so nothing it changes reaches the next exercise
(ADR-0011).
_Avoid_: run

**Pin row**:
An equation that holds only its own variable and fixes it to a number in the
solved year (MANAGE: `e_tVat`, `e_pwm`). It adds a column and a row to a square
system and no economics.
_Avoid_: dummy equation

**Lag cell**:
A variable `<var>_lag`, fixed at the previous year's level, that stands for
`x.l(t-1)` of a GAMS model. Blocks do not know periods, so the step that advances
the year sets it (ADR-0006).
_Avoid_: previous-period variable

## Periods and solving

**Period**:
One of the time points a multi-period model solves: today `base`, `check` and
`shock`.
_Avoid_: step, stage

**Base**:
The period that holds the calibrated benchmark levels.
_Avoid_: benchmark period, t0

**Updated database**:
The database at the end of a run (GEMPACK's `updated.har`): the value headers
at the solution, plus any parameter the model updates with the data (GTAPCOUR's
`CVR` and `SCAL`). A chain reads it as its next base.
_Avoid_: post-shock SAM, new benchmark

**Chain**:
Consecutive shocks, each run on the updated database the one before it left
and calibrated again on it, as RunGTAP chains runs (`gtapcour.periods`).
_Avoid_: multi-shock run, recursive dynamics

**Check**:
The period between base and shock, solved with the standard closure; the shock
is measured from it. It usually replicates the benchmark, but need not (a
baseline path moves it), and with base calibrated it is not solved.
_Avoid_: replication, validation period

**Seed**:
The starting values of the variables handed to the solver for a period.
_Avoid_: initial guess

**Base calibrated**:
The mode in which the base starts from a point the model itself has settled to,
rather than from the reference levels; required to match GEMPACK.
_Avoid_: settled base, self-calibrated

**Step path**:
A shock walked in K equal step periods (`step_1 ... step_K`) after `check`,
each solved from the previous one, so a row that needs the previous period (a
Divisia increment) has it. GTAP 6.2 walks every shock this way.
_Avoid_: substeps, homotopy

**Welfare decomposition**:
The split of a region's EV into what taxes, endowments, technology, population,
the terms of trade and the investment-saving prices contribute, added up along
the shock (GEMPACK's `E_EV_ALT`, `decomp.har`).
_Avoid_: Huff decomposition, welfare breakdown

**Richardson extrapolation**:
Combining a K-step and a 2K-step path as `(4 X_2K - X_K) / 3`, which removes
the trapezoid error of a Divisia chain (it falls 4x per doubling of K). GTAP
6.2's default compares GEMSIM with the K = 2 and 4 paths combined this way.
_Avoid_: extrapolated path, averaging

**Hermite path**:
A step path whose reports come from a few nodes (8 by default): each node's
derivative from its neighbours (five-point differences), the path between nodes
by cubic Hermite interpolation, the Divisia levels and every report integrated
on that filled path and combined by Romberg. GTAPCOUR walks every shock this way
on the family backend; it replaces the two Richardson paths there.
_Avoid_: spline path, few-step Richardson

**Fisher variant**:
GTAP 6.2's end-point alternative to the step path: one solve of the shock, each
Divisia row replaced by a Fisher index (the geometric mean of the Laspeyres and
Paasche forms between `check` and the shock). A template flag, measured but not
held to the parity tolerance.
_Avoid_: one-step mode, Fisher closure

## Data

**SAM**:
A social accounting matrix: the square table of flows between accounts that a
model is calibrated from.
_Avoid_: IO table, MIP (an input-output table is a different object that a SAM
can be built from)

**Mother SAM**:
The table of every account and every flow that some model of equilibria has. The SAM of a
model is the mother SAM with some rows and columns left out
(`docs/site/guide/sam_accounts.md`). It is a map, not a file any model reads.
_Avoid_: master SAM, macro SAM (one country's SAM with few accounts)

**HAR**:
GEMPACK's header array file format, which holds GTAP data and parameters.
GEMPACK solutions (`.sl4`) are a separate format with the same structure.
_Avoid_: header file

**ID01 guard**:
A TABLO factor `ID01[V]` that is 1 where the data `V` is 0, so a percent change
of a zero flow is pinned to 0. In a levels template the cell has no row and is
fixed at its base, and the comparison leaves it out.
_Avoid_: zero guard, dummy

**(change) variable**:
A TABLO variable declared `(change)`: its result is an ordinary change, not a
percent change (SIMPLE's `delB`). Its levels counterpart is compared as a
difference between periods.
_Avoid_: delta variable, absolute variable

**(linear,change) variable**:
A TABLO variable declared `(linear,change)` with no levels counterpart (GTAP's
EV decomposition `CNT*`, `EV_ALT`): its result is the path sum of its
linearised right-hand side, which a levels template takes as the trapezoid sum
over a step path.
_Avoid_: change variable (that is the `(change)` kind), welfare variable

**Divisia index**:
An index whose log change is the value-weighted mean of its components' log
changes, with weights that move along the shock (SIMPLE's `xgdp`). It has no
formula in the end point; a template computes it as a chain (Tornqvist) over
solves along the shock.
_Avoid_: Laspeyres, real GDP (when the index meant is the chained one)

## Validation

**Oracle**:
The reference output a model is compared against: the output of GAMS or
GEMPACK.
_Avoid_: ground truth, golden file

**Parity gate**:
A test that compares a template against its oracle and fails below a fixed
floor; the GTAP gates must pass before a push that touches GTAP.
_Avoid_: parity test, regression test

**Gragg's method**:
The solution method GEMSIM uses here: the linearised system is integrated with
Gragg's modified midpoint rule in N, 2N and 3N steps (written `2-4-6`,
`8-16-24`) and the three results are extrapolated. Its
accuracy on a cell is what a finer run (more steps) moves; a gap that moves to
ours under a finer Gragg run is GEMSIM's, not ours.
_Avoid_: Euler, multistep (GEMSIM's other methods)

## Specs

**Baseline**:
The description of what an architecture area does today, one requirement per
behavior.
_Avoid_: current spec

**Change**:
A proposed modification to one area, with its proposal and its deltas, open until
archived.
_Avoid_: proposal, RFC

**Delta**:
One requirement a change adds, modifies or removes in a baseline.
_Avoid_: diff, patch

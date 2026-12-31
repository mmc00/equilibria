# Equations as LaTeX, and two models side by side: design

## Intent

The maintainer wants each block to say its own equations, generated from the code, and wants to
compare any two blocks as a user of the library. The equations also go in papers and in the
documentation, where they show what the software really solves.

**Goals**

- A formula is generated, never written by hand, and is proved equal to the model's equation.
- The names are the code's by default. A dictionary translates only when showing.
- Comparing is easy to read: common symbols by default, differences marked.

**Not goals**

- PEP, whose equations are not in blocks.
- Changing any number a model gives.
- Computer algebra: a formula is shown as the code writes it, not rearranged.
- A web application or an interactive editor.

**It fails if** a printed formula can be wrong without a test failing, or if each new block
needs its LaTeX written by hand.

## Context

Pyomo and JAX build a model from the same `build_expression` of each `SymbolicEquation`. That
code sees numbers, not formulas: a share arrives as `0.42`, a sum arrives as one term per
region, and a cell with a zero share is skipped. Elasticities often come from Python helpers
(`_get_sigmap(r, a)`) and not from the model.

A throwaway spike (2026-12-31, commit `63daffeb`, not kept) replaced those numbers with numbers
that remember their name, and ran the GTAP v7 blocks once more:

| Result on `gtap7_3x3` | Equations |
|---|---|
| Same value as the model at random levels, in every cell | 93 of 99 |
| Not equal, or an error | 5: `eq_ptmg`, `eq_pdeq`, `eq_facty`, `eq_gdpmp`, `eq_ytax` |
| Not measured (it ran out of time) | 1 |

In the production block all 10 had the right value, but one was not the right formula: `eq_xs`
printed `x[r,i,i]` instead of the sum over activities. In that dataset each activity makes one
good with the same label, so the value cannot tell the two apart. **The numeric check is
necessary and not sufficient.** Only the production block was read by eye.

## Approaches

1. **Numbers that remember their name (chosen).** Run the block's own code with parameters and
   elasticities that carry a name, and rebuild the sums. No second version of an equation
   exists. Cost: each model needs a small sample base.
2. **Translate the Python source.** Keeps the letters, but every helper, `if` and closure in
   the blocks would have to be understood by the translator. It breaks when code style changes.
3. **LaTeX written by hand, with a numeric check.** The best-looking output, but about 100
   equations for GTAP v7 alone, and each change is done twice.

The maintainer chose 1.

## What the user sees

```python
from equilibria import equations

equations.show("gtap7:production")                    # names of the code
equations.show("gtap7:production", names="gempack")   # names of the TABLO file
equations.show("gtap7:production", names="gams")
equations.show("gtap7")                               # every block of the model
equations.show("gtap7:production", closure=my_closure) # the form another closure gives
equations.show(my_block, sets=my_sets)                # your own block, with its values

equations.compare("gtap7:production", "manage:production")          # common symbols
equations.compare("gtap7:production", "manage:production", names="code")
equations.compare(["gtap7:production", "gtap7:eq_xfeq", "gtap7:eq_xaa_activity"],
                  "manage:production")                # several blocks or single equations
equations.compare(CESTree(...), CESTree(...))
```

The result shows itself in a notebook and has `.to_html(path)`, `.to_latex(path)` and
`.to_pdf(path)`. `to_pdf` needs a LaTeX installation and says so if there is none.

`show` gives, for each equation: its name, one line saying what it is, the formula, and the
original equation's name when the correspondence has it.

`compare` gives one row per pair of equations, two columns, and a short line with what differs.
Equations with no partner come at the end under "only in". Either side takes one block, one
equation, or a list, because models divide the work differently: the split of output between
goods is in `production` in GTAP and in `make` in MANAGE, and the demand for each factor
(`eq_xfeq`) and each intermediate (`eq_xaa_activity`) is outside `production` in GTAP and inside
the tree in MANAGE. When the partner of an equation is in a block that was not asked for, "only
in" says which block has it.

## How it works

**1. Names that travel with the numbers.** A describing model stands in for the Pyomo or JAX
model. Its parameters, variables and elasticities return a number that also knows its name and
indices. It behaves as its number in an `if`, and builds a formula tree in arithmetic. It is
used only for describing: solving never sees it.

**2. Index letters.** In the sample base (point 3) a label belongs to one set, so the label says
its letter and no block has to be edited.

**3. A sample base per model.** The formulas are read on a small base made for this, not on the
user's data. In it no two sets share a label, every sum has at least two terms, and every kind of cell
the block writes is present. For a nested tree, where a non-zero share is an edge, that means a
small tree with at least two children per parent, not a full share table. So nothing is confused
or missing, and a block can be described without building the whole model. It is made from a
public dataset already in the repo. A block object that the user passes is described on its own
values, because the library cannot invent them; the result says when a sum has only one term
there.

**4. Sums.** Terms that differ only in one index become one `Σ`.

**5. Cases.** One equation can take several forms, and the code picks one per cell:

- elasticity equal to 1 (in GTAP v7 only with `unit_sigma="gempack"`), or infinite;
- in `CESTree`: elasticity 0 (Leontief), elasticity 1, and an additive parent.

`show` prints the ordinary form under the model's default closure and names the other cases;
`cases="all"` prints each one with its condition. The sample base has a variant for each case. A
factor that enters only in some cells, as the shifter of the top parent in `CESTree`, is printed
in the formula with its condition below. Weights and constants that a helper computes (the
Cobb-Douglas rows) are printed as `w` and `c`, with their definition below.

**6. Names.** `compare/maps/*_names.yaml` pairs the equations and variables of GAMS with ours,
and has no parameters. This work adds the parameters for GAMS, and a GEMPACK column for
variables and parameters, filled from the TABLO file and checked against `gtap7_corong.yaml`.
A translation can be an expression, because some
originals are defined another way: `omegas` is `-ETRAQ`, `sigmas` is `1/ESUBQ`, and
`1 + prdtx_rai` is `TO`. Nothing else changes: the indices keep the order of the code. A name with no translation stays as
in the code and is listed below the formula; many shares of the levels form have no GEMPACK
name, and that is expected.

**7. Roles.** To compare, the library must know that `va` in GTAP and `xfac` in MANAGE are both
"quantity of an input". One file per model gives each equation, variable and parameter a role,
and one shared table gives each role its symbol. A generic block such as `CESTree`, whose
variable names are chosen by the user, takes its roles from its own fields (`quantity`, `price`,
`alpha`, `sigma`, `shifter`):

| Role | Symbol | GTAP v7 | MANAGE |
|---|---|---|---|
| quantity of an input | `Q` | `va`, `nd` | `xfac` |
| price of an input | `P` | `pva`, `pnd` | `pxfac` |
| share | `α` | `ava_param`, `and_param` | `p_alphaXfac` |
| elasticity | `σ` | `sigmap` | `p_sigmaXFac` |
| productivity | `λ` | `lambdava`, `lambdand`, `axp` | `lambdaxfac` |

Equations are paired by role, not by name. One equation may pair with several: MANAGE writes
every level of its production tree in one equation, GTAP writes one per level.

**8. Differences.** Found by comparing the two formula trees, and said in short fixed phrases:
an extra index, a sum on one side, a term on one side, another functional form, a parameter on
one side that is a variable on the other. When the trees differ but the two equations have the
same solution at random levels, the line says "same equation, solved for another term". There
are no written comments on the economics.

## Verification

- **Each formula against the model.** The printed tree is evaluated at random levels in every
  cell and compared with the block's own expression, to 1e-9 relative. It is done on the sample
  base and on a second, real dataset, with every case.
- **Each index.** The sample base makes a wrong letter give a wrong value. A test proves it with
  the `eq_xs` case above.
- **By eye, once.** The maintainer reads the page of each block before it is published. For GTAP
  v7 it is read against the TABLO equation of the same row.
- **Every name.** A test fails if a variable or parameter of a covered block has no role, or if
  a name in a map is not in the model.
- **The blocks that are edited** keep their numbers: the photos stay valid and the GTAP gates
  pass.
- An equation that cannot be described raises an error with its name. It is never left out
  silently, and never printed unproved.

## Order of work

Each step is one pull request that is useful alone.

1. `show` for the GTAP v7 production block: 10 of 10 equations, with the names of the code and
   of GAMS and GEMPACK.
2. `compare` for GTAP v7 and MANAGE production, with `eq_xfeq` and `eq_xaa_activity` of GTAP,
   so that every level of the two trees has its partner.
3. The rest of GTAP v7, with its page in the documentation beside the MAR-294 table.
4. The other models built with blocks, one at a time, and the map of blocks per model.

After step 2 the maintainer decides if the comparison is worth extending.

## Left to the builder

The module layout, the class names, how the formula tree is stored, the HTML style, and which
public dataset the sample base comes from.

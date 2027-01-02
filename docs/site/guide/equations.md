# The equations of a model

`equations.show` prints the equations of a block as formulas. They are generated from the
code of the block, not written by hand, so they are the equations the model solves.

```python
from equilibria import equations

view = equations.show("gtap7:production")
print(view)
```

In a notebook, leave `view` on the last line of a cell and the formulas appear rendered. The
demand for value added (`eq_va`) is:

```{math}
\mathit{va}_{r,a} = \mathit{ava\_param}_{r,a}\, \mathit{xp}_{r,a}\, \left(\frac{\mathit{px}_{r,a}}{\mathit{pva}_{r,a}}\right)^{\mathit{sigmap}_{r,a}}\, \left(\mathit{axp}_{r,a}\, \mathit{lambdava}_{r,a}\right)^{\mathit{sigmap}_{r,a} - 1}
```

These are the blocks you can print today:

| Block | Equations | What it covers |
|---|---|---|
| `gtap7:production` | 10 | costs and output of each activity |
| `gtap7:supply` | 3 | the supply of each good to the domestic market and to exports |
| `gtap7:factors` | 8 | demand, supply, prices and taxes of the factors, and the capital stock |
| `gtap7:closure` | 10 | the price indices of factors, the numeraire and Walras's law |
| `gtap7:demand` | 27 | private, government and investment demand, utility, the price of saving, and the returns to capital |
| `gtap7:trade` | 25 | the demand of each agent for domestic and imported goods, trade between regions, and transport margins |
| `manage:production` | 10 | the production tree of MANAGE |

One equation can be asked for by its name: `equations.show("gtap7:eq_va")`. MANAGE has the names of its code and those of GAMS.

## The names of the original

The names are those of the code. `names="gams"` and `names="gempack"` write the same formulas
with the names of the GAMS model (van der Mensbrugghe, 2018) or of the TABLO file `gtapv7.tab`:

```python
view = equations.show("gtap7:production", names="gempack")
```

```{math}
\mathit{QVA}_{r,a} = \mathit{ava\_param}_{r,a}\, \mathit{QO}_{r,a}\, \left(\frac{\mathit{PO}_{r,a}}{\mathit{PVA}_{r,a}}\right)^{\mathit{ESUBT}_{r,a}}\, \left(\mathit{AO}_{r,a}\, \mathit{AVA}_{r,a}\right)^{\mathit{ESUBT}_{r,a} - 1}
```

GEMPACK solves the equations in percentage changes, so it has no name for the share
parameters of the levels form. Such a name stays as in the code, and each equation lists it in
`untranslated`. Two elasticities have another definition there: `omegas` is `-ETRAQ` and
`sigmas` is `1/ESUBQ`. The formulas are written that way. When the original has one name for two
of the code, as `QPA` for `xaa` of the household and `xc`, the formula keeps the names of the
code. A GEMPACK name is in capitals: it is
the level of the variable, `QVA`, and not its percentage change, `qva`.

## The other forms of an equation

An equation can change its form with the data. The view says when, and `cases="all"` prints
each form:

| Condition | What changes |
|---|---|
| elasticity equal to 0 | the inputs are used in fixed proportions, and the prices leave the demand |
| elasticity equal to 1 | the price index is the Cobb-Douglas one, in logs |
| infinite elasticity | the prices are equal, and the quantities add up |
| technology shifters in the data | the index uses each share parameter, not one share and its complement |
| finite elasticity between the domestic market and exports | each market has its price, and the supply goes where it pays more |
| factor that moves between activities with a finite elasticity | each activity pays its own price, and the factor goes where it earns more |
| factor specific to an activity | each activity has its own supply, and there is no common market |
| finite elasticity between the destinations of exports | each destination has its price, and the exports go where it pays more |
| good that no region sells as a transport margin | its world price is the numeraire |
| Cobb-Douglas private demand (SUBPAR equal to 0) | the budget shares are constant, and the utility is a product |

```python
view = equations.show("gtap7:production", cases="all")
```

Another closure can also give another form. Pass the one of your run:

```python
from equilibria.gtap import ClosureConfig

view = equations.show(
    "gtap7:production", closure=ClosureConfig.gtap_default().model_copy(update={"if_sub": True})
)
```

With `if_sub=True` the price of an import is written with its taxes and its transport inside the
demand of each region (`eq_xweq`). The tax on exports is there the rate in the data, `rtxs`, and a
shock to `exptx` is an error.

The capital account is where the closures differ most. With `savf_flag="capFlex"`, the default,
`eq_savf` makes the returns equal. With `capFix` and `capShrFix` it fixes the saving from abroad or
the share of each region in world investment, and the block has one equation more, `eq_rorg`, the
world return.

## Two models side by side

`equations.compare` pairs the equations of two models by what they say, and writes both with
the same symbols:

```python
view = equations.compare(
    ["gtap7:production", "gtap7:eq_xfeq", "gtap7:eq_xaa_activity"], "manage:production"
)
```

GTAP v7 has one equation for each nest, and MANAGE one for the whole tree. The demand for value
added is in GTAP v7 (`eq_va`):

```{math}
Q_{\text{va},r,a} = \alpha_{\text{va},\text{xp},r,a}\, Q_{\text{xp},r,a}\, \left(\frac{P_{\text{xp},r,a}}{P_{\text{va},r,a}}\right)^{\sigma_{\text{xp},r,a}}\, \left(\lambda_{\text{xp},r,a}\, \lambda_{\text{va},r,a}\right)^{\sigma_{\text{xp},r,a} - 1}
```

and in MANAGE (`e_xfac`), where `c` is the input and `p` the nest it is in:

```{math}
Q_{c,a} = \sum_{p} \alpha_{c,p,a}\, Q_{p,a}\, \left(\lambda_{c,a}\, \lambda_{p,a}\right)^{\sigma_{p,a} - 1}\, \left(\frac{P_{p,a}}{P_{c,a}}\right)^{\sigma_{p,a}}
```

Under each pair the view lists what differs. For this one:

- index r only in GTAP v7
- sum over p only in MANAGE

It starts with a table of the symbols, with the names each model gives them, and ends with the
equations that have no pair, saying where the other model has its own when it has one.
`names="code"` leaves each model its names.

"Same equation, solved for another term" is not read from the formulas: both are solved at
random levels, and they have to give the same number to 1e-9. When that needs the shares of a
nest to add up to 1, as in the top nest of GTAP v7, the view says so. The comparison is of the ordinary
form of each equation, the one `show` prints first; a note says when an equation has another.

A side can also be a `CESTree` of your own, or a list of blocks, equations and trees.

## Save them

```python
view.to_html("production.html")
view.to_latex("production.tex")
```

`view.to_pdf("production.pdf")` writes a PDF, and needs `pdflatex` on the computer. The HTML
page loads KaTeX from the internet to draw the formulas; without a connection it shows their
LaTeX.

## How we know they are right

The tests give random values to the variables and parameters and compare each printed formula
with the equation of the model, in every cell, on the sample base and on the bundled `nus333`
and `9x10`; for MANAGE, on Ghana and Costa Rica. They have to agree to 1e-9. Another test changes each formula in one place, a name,
an index or an operation, and requires the comparison to fail.
The ones of MANAGE are those of one capital: with old and new capital (`gha_gtap9_vintages`) the rows have
more terms, which are not printed yet.

The supply, factors, factor price indices, demand and trade of GTAP v7 are also compared with Corong et al.
(2017), the article of the model. It writes the equations in percentage changes, so the test
turns each formula into percentage changes and requires the coefficients of the article. The
price index of the factors, the price of a composite good with an elasticity of 1, the price
index of private consumption and the price of saving have them at the
base: see
[the correspondence](gtap7_corong_correspondence.md).

The formulas are read on a small sample base, not on your data: a copy of `nus333` where every
activity makes every good and uses every factor, every region trades with every other, and every
good is sold as a transport margin. So a sum shows every term it can have, and a
flow that is zero in your data is not left out of the formula. The sample of MANAGE has
two nests over two commodities.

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

Today there is one block, `gtap7:production`: the ten equations of the production of GTAP v7.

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
`sigmas` is `1/ESUBQ`. The formulas are written that way. The model does not read `ESUBC` from
the data yet: `sigmand` takes the value of `ESUBT`, and `eq_pndeq` says so in a note. A GEMPACK name is in capitals: it is
the level of the variable, `QVA`, and not its percentage change, `qva`.

## The other forms of an equation

An equation can change its form with the data. The view says when, and `cases="all"` prints
each form:

| Condition | What changes |
|---|---|
| elasticity equal to 1 | the price index is the Cobb-Douglas one, in logs |
| infinite elasticity | the prices are equal, and the quantities add up |
| technology shifters in the data | the index uses each share parameter, not one share and its complement |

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
and `9x10`. They have to agree to 1e-9. Another test changes each formula in one place, a name,
an index or an operation, and requires the comparison to fail.

The formulas are read on a small sample base, not on your data: a copy of `nus333` where every
activity makes every good and uses every factor. So a sum shows every term it can have, and a
flow that is zero in your data is not left out of the formula.

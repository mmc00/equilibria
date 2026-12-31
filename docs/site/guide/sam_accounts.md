# The SAM of each model, side by side

A social accounting matrix (SAM) is a square table that says who pays whom in an economy
in one year. A model starts from it: the calibration finds the parameters that make the
SAM an equilibrium.

This page starts with a drawing, then shows the same thing as a table, and then compares the
models: the accounts they have, how each account decides, what is checked when their data
are loaded, and what `equilibria doctor` checks.

<!-- The tables between "sam:" markers are generated: do not edit them by hand.
     Regenerate: uv run python scripts/dev/write_sam_guide.py -->

## The idea in one drawing

```{raw} html
:file: ../../assets/sam/mother.svg
```

Money goes around in a circle. The numbers of a real SAM are the sizes of these arrows:

1. People and governments **spend** on goods (orange, right side, down to COM).
2. That money goes to the **sectors** that make the goods, or abroad for imports.
3. Sectors pay for **inputs**, and pay **wages and profits** to labor and capital (green).
4. That income gets back to **households**, and the circle starts again.

On the way, some of it is paid in **taxes** (red), which reach the government, and some is
**saved** (purple), which pays for investment. Nothing is lost: what comes into a box goes
out of it.

The models draw the same circle and differ in one place, how the income gets back to who
spends it:

| Kind of model | Who gets the income | Models |
|---|---|---|
| Income by institution | households, and enterprises that pay them dividends | simple_open (households only), PEP, MANAGE |
| One regional household | a single account takes all the income and all the taxes, and divides them into private spending, public spending and saving | GTAP 7, GTAP 6.2, GTAPCOUR |
| Half a circle | nobody: the data stop at wages and profits | SIMPLE |

The guide of each model has this drawing with its own numbers, and says where they come from:

| Model | Its SAM | Example data |
|---|---|---|
| simple_open | {ref}`simple_open <sam-simple-open>` | Hosoe's two goods |
| PEP-1-1 | {ref}`PEP <sam-pep>` | the SAM of PEP's own example |
| MANAGE-WB | {ref}`MANAGE <sam-manage>` | Ghana, GTAP 9 |
| GTAP 7 | {ref}`GTAP 7 <sam-gtap7>` | United States in `nus333` |
| GTAP 6.2 | {ref}`GTAP 6.2 <sam-gtap6>` | United States in `gtap6_3x3` |
| GTAPCOUR | {ref}`GTAPCOUR <sam-gtapcour>` | Morocco in `gtapcour_28x3` |
| SIMPLE | {ref}`SIMPLE <sam-simple>` | Horridge and Pearson's five sectors |

## How to read a SAM

A SAM is that drawing written as a table: each arrow is a cell.

Two rules are enough:

1. **The row receives and the column pays.** The cell in row COM, column HHD is what
   households pay for commodities.
2. **Each account receives as much as it pays.** The total of its row equals the total of
   its column.

This is simple_open, the smallest one here, first as a drawing and then as a table, in
percent of GDP. Look for the same numbers in both:

```{raw} html
:file: ../../assets/sam/simple_open.svg
```

<!-- sam:simple_open -->

| receives ↓ pays → | ACT | COM | FAC | HHD | GOV | TAX | INV | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `BRD`, `MLK` |  | 151.0 |  |  |  |  |  |  | 151.0 |
| **COM** commodities: `BRD`, `MLK` | 53.9 |  |  | 49.0 | 32.4 |  | 30.4 | 11.8 | 177.5 |
| **FAC** factors: `CAP`, `LAB` | 88.2 |  |  |  |  |  |  |  | 88.2 |
| **HHD** households: `HOH` |  |  | 88.2 |  |  |  |  |  | 88.2 |
| **GOV** government: `GOV` |  |  |  |  |  | 34.3 |  |  | 34.3 |
| **TAX** taxes: `IDT`, `TRF` | 8.8 | 2.9 |  | 22.5 |  |  |  |  | 34.3 |
| **INV** saving and investment: `INV` |  |  |  | 16.7 | 2.0 |  |  | 11.8 | 30.4 |
| **ROW** rest of the world: `EXT` |  | 23.5 |  |  |  |  |  |  | 23.5 |
| **Total** | 151.0 | 177.5 | 88.2 | 88.2 | 34.3 | 34.3 | 30.4 | 23.5 |  |

<!-- /sam -->

Follow the money around it:

1. **Production.** Down the column ACT, sectors pay for inputs (row COM), for labor and
   capital (row FAC) and for the production tax (row TAX). The total is the cost of what
   they make, and they sell it all to COM.
2. **Supply of goods.** Down the column COM, that output, the tariffs and the imports (row
   ROW) add up to the supply of goods.
3. **Demand.** Along the row COM, the same total is used as inputs, consumption, public
   consumption, investment and exports.
4. **Income.** Factors hand what they earn to households. Households consume, pay taxes and
   save. The government collects the taxes, consumes and saves.
5. **Saving.** Along the row INV, the saving of households, government and the rest of the
   world adds up to investment. The rest of the world saves here because the country
   imports more than it exports.

## The mother SAM

The *mother SAM* has every account and every flow that some model of equilibria has. The
SAM of a model is the mother SAM with some rows and columns left out. It is a map, not a
file: no model reads all of it.

<!-- sam:mother -->

| receives ↓ pays → | ACT | COM | FAC | REG | HHD | ENT | GOV | TAX | INV | STK | DEBT | ROW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities |  | Q |  |  |  |  |  |  |  |  |  |  |
| **COM** commodities | IO | MG |  |  | C |  | G |  | I | DS |  | E |
| **FAC** factors | VA |  |  |  |  |  |  |  |  |  |  |  |
| **REG** regional household |  |  | YF |  |  |  |  | T |  |  |  |  |
| **HHD** households |  |  | YF | SP |  | DV | TR |  |  |  | IN | TR |
| **ENT** enterprises |  |  | YF |  | TR |  | TR |  |  |  |  |  |
| **GOV** government |  |  |  | SP | TR | TR |  | T |  |  | IN | TR |
| **TAX** taxes | T | T | T |  | T | T |  |  |  |  |  |  |
| **INV** saving and investment |  |  | DP | S | S | S | S |  |  |  |  | SF |
| **STK** stocks |  |  |  |  |  |  |  |  | DS |  |  |  |
| **DEBT** interest on debt |  |  |  |  | IN |  | IN |  |  |  |  | IN |
| **ROW** rest of the world |  | M | YF |  | TR | DV | TR |  |  |  | IN |  |

<!-- /sam -->

<!-- sam:legend -->

|  | Code | The column pays the row for |
|---|---|---|
| **Production** | Q | what the sectors sell |
|  | IO | intermediate inputs |
|  | VA | value added: wages, profits, rents |
|  | MG | trade and transport margins |
| **Demand and trade** | C | private consumption |
|  | G | public consumption |
|  | I | investment |
|  | DS | stock changes |
|  | E | exports |
|  | M | imports |
| **Income** | YF | factor income, profits included |
|  | SP | what the region gives to private and to public spending |
|  | DV | dividends |
|  | TR | transfers |
|  | IN | interest |
| **Taxes** | T | taxes less subsidies, paid to TAX and then to who collects them |
| **Saving** | S | saving |
|  | DP | depreciation |
|  | SF | foreign saving: imports and payments abroad less receipts |

<!-- /sam -->

The layout follows the schematic SAM in the documentation of IEEM ([Banerjee, Cicowiez,
Vargas and Horridge,
2019](https://www.cedlas.econo.unlp.edu.ar/wp/wp-content/uploads/doc_cedlas253.pdf),
Table 2). It adds the accounts that some model here keeps apart: REG, ENT, TAX, STK and
DEBT.

## Which accounts each model has

The names are the ones in the data of the model. An empty cell means that the model does
not have the account.

Models of one country, which start from a SAM:

<!-- sam:names_country -->

| Account | simple_open | PEP-1-1 | MANAGE-WB | IEEM (raw Excel) |
|---|---|---|---|---|
| **ACT** activities | `BRD`, `MLK` | `J` | `a-*` | activities |
| **COM** commodities | `BRD`, `MLK` | `I`, `X` | `c-*` | commodities, margins |
| **FAC** factors | `CAP`, `LAB` | `L`, `K` | `f-*` | factors |
| **HHD** households | `HOH` | `AG.HRP`, `AG.HUP`, `AG.HRR`, `AG.HUR` | `h-*` | households |
| **ENT** enterprises |  | `AG.FIRM` | `e-*` | enterprises |
| **GOV** government | `GOV` | `AG.GVT` | `g-*` | government |
| **TAX** taxes | `IDT`, `TRF` | `AG.TI`, `AG.TM`, `AG.TD`, `AG.`factor | `t-*` | no group of its own |
| **INV** saving and investment | `INV` | `OTH.INV` | `i-*` | savings, investment |
| **STK** stocks |  | `OTH.VSTK` |  |  |
| **DEBT** interest on debt |  |  | `debt_0` |  |
| **ROW** rest of the world | `EXT` | `AG.ROW` | `w-*` | rest of the world |

<!-- /sam -->

Models that read GEMPACK files. In the GTAP ones the names are sets (`ACTS`) or headers
(`VDPP`):

<!-- sam:names_gempack -->

| Account | GTAP 7 | GTAP 6.2 and GTAPCOUR | SIMPLE |
|---|---|---|---|
| **ACT** activities | `ACTS` | `PROD_COMM` | `IND` |
| **COM** commodities | `COMM` | `TRAD_COMM` | `COM` |
| **FAC** factors | `ENDW` | `ENDW_COMM` | `Capital`, `Labor` |
| **REG** regional household | `REG` | `REG` |  |
| **HHD** households | `VDPP`, `VMPP` | `VDPA`, `VIPA` | `Hou` |
| **GOV** government | `VDGP`, `VMGP` | `VDGA`, `VIGA` | `Gov` |
| **TAX** taxes | two prices of a flow | two prices of a flow |  |
| **INV** saving and investment | `VDIP`, `VMIP`, `SAVE`, `VDEP` | `CGDS`, `SAVE`, `VDEP` | `Inv` |
| **ROW** rest of the world | the other regions | the other regions | `Exp`, `imp` |

<!-- /sam -->

The differences that matter most when you move data from one model to another:

- **Who receives the income.** In simple_open, PEP and MANAGE it goes to households, and in
  the last two also to enterprises. In the GTAP models it goes first to a regional household,
  which divides it among private spending, public spending and saving. SIMPLE does not say.
- **Transfers.** Only PEP and MANAGE have them.
- **Taxes.** simple_open, PEP and MANAGE have accounts for them. The GTAP models store most
  flows at two prices, and the tax is the difference. The data of SIMPLE have none.
- **Exports.** PEP has separate accounts for exported goods (`X`), because a sector gets
  another price for them. In the other models exports are a use of the same commodity.
- **IEEM** has a reader here and no model: `equilibria.sam_tools` turns its Excel SAM into
  one for PEP. IEEM can also carry accounts for the environment (water, land, waste,
  emissions) in physical units; the reader does not use them.

## How each account decides

Two models can have the same accounts and still give different results, because the SAM says
how much was paid and not why. This is what each model adds:

| | simple_open | PEP-1-1 | MANAGE-WB | GTAP 7, GTAP 6.2, GTAPCOUR | SIMPLE |
|---|---|---|---|---|---|
| Countries | one | one | one | several | one |
| Years | one, before and after a shock | one, before and after a shock | each year starts from the last one; today one year is solved (2015) | one, before and after a shock | one, before and after a shock |
| Household basket | Cobb-Douglas | LES | CDE | CDE | Cobb-Douglas |
| Household saving | a fixed share of income | a fixed part plus a share of income | a choice between saving and spending | the regional household divides its income into private spending, public spending and saving | not in the data |
| Government | saves a fixed share of its revenue and spends the rest | spends a fixed amount; its saving is what is left | consumes a fixed share of real GDP; borrows if taxes are not enough | gets a share of regional income; no deficit | spends a share of GDP |
| Investment | all the saving | all the saving, less stocks | private saving left after the public deficit, plus foreign saving | a global bank divides world saving among regions | a share of GDP |
| Stocks | none | fixed quantities | switched off for Ghana | no account of their own | none |
| Foreign saving | fixed, in foreign currency | fixed; the exchange rate is the numeraire | a fixed share of GDP | the result of the global bank | not in the data |

These are the closures the models come with. GTAPCOUR can also run a second shock on the data
that the first one left, but those are not years: no capital is added between them.

### How does a household choose its basket?

The rule is the same in every model: the basket that gives the most welfare for the money.
The functions differ in how they describe tastes, and in what they need besides the SAM:

| Function | What it says | From the SAM | From outside |
|---|---|---|---|
| Cobb-Douglas | each good keeps a fixed share of spending | the shares | nothing |
| LES | first a minimum of each good; what is left goes in fixed shares | spending today | income elasticities and the Frisch parameter, which give the minimum |
| CDE | each good reacts in its own way to income and to prices | spending today | two parameters for each good, one for income and one for substitution |

An example of the CDE, with numbers made up for this page. A household spends 100:

| | Food | Clothes | Services |
|---|---|---|---|
| Spending today | 40 | 30 | 30 |
| Income parameter | 0.3 | 1.0 | 1.6 |
| Spending when income rises 50 % | 50 (+25 %) | 47.5 (+58 %) | 52.5 (+75 %) |
| Share of spending after that | 33 % | 32 % | 35 % |

Food grows less than income because its income parameter is the lowest, so its share falls.
The model does not know what food is: it reads the parameter. If the parameter is wrong, the
result is wrong too, and no check of the data sees it.

The **CES** is in all the models, one step later: it chooses between the domestic and the
imported good.

### Does the government follow a rule or a behavior?

A rule in simple_open, PEP, MANAGE and SIMPLE. In PEP it is accounting: spending is given, and
saving closes the budget. In the GTAP models it is behavior: public spending gives welfare to
the regional household, which decides it together with private spending and saving. It is
a share of all the income of the region, and not only of the tax collected.

### What is the bank?

The account INV is not a bank that lends. It is a balance: all the saving on one side, all the
investment on the other, and both add up to the same. Investment is buying today what is used
to produce tomorrow, such as cement and machines.

In the GTAP models there is one balance for the whole world. The household is one per region;
the bank is global. It divides investment in one of these ways:

- **Returns are equalized**: it invests until the expected return, adjusted for risk, moves
  together in every region (`capFlex` in GTAP 7, `RORDELTA = 1` in GTAP 6.2).
- **Something is held fixed**: the trade balance of each region (`capFix` in GTAP 7), or its
  share of world net investment (`capShrFix` in GTAP 7, `RORDELTA = 0` in GTAP 6.2).

### When does a new machine produce?

In a model of one period, never: investment is demand today, and the sectors produce with the
capital they already had. In MANAGE it produces the next year. With the capital of Ghana in
2014 set to 100:

| Capital in 2014 | Worn out | Bought in 2014 | Capital in 2015 |
|---|---|---|---|
| 100 | -4.0 | +12.3 | 108.3 |

That step from one year to the next is what makes a model recursive dynamic.

## What is checked when the data are loaded

If a check fails, the load stops with an error that says what is wrong and where. "No" means
that nobody looks: a file with that mistake loads.

Models of one country:

| Check | simple_open | PEP-1-1 | MANAGE-WB | IEEM (raw Excel) |
|---|---|---|---|---|
| What the model needs is there | the six named accounts | government, rest of the world, saving, and some labor, capital, sectors and goods | the symbols of a GAMS run of MANAGE | the ten groups |
| The labels are the ones of the model | rows equal columns | yes, and no account twice | every account is in the set of accounts | the order of the groups; the names of the columns are the ones of the rows; no account twice in a group |
| Every value is a number | no text | yes | yes, and so are the 2014 levels | yes; an empty cell is zero |
| Signs | no | sales, purchases, wages and trade are not negative | sales, purchases, factor payments and trade are not negative | no |
| The data balance | each account | each account | each account, and the 2014 levels are the flows of the SAM | it warns and names the accounts; it stops if `balance_ras` cannot balance them |
| Largest gap allowed | 1e-9 of the largest cell | 0.01 % of the account | 0.01 % of the account; 0.0001 % for the levels | 0.01 % of the account |

Models that read GEMPACK files:

| Check | GTAP 7 | GTAP 6.2 | GTAPCOUR | SIMPLE |
|---|---|---|---|---|
| What the model needs is there | every flow and elasticity | every flow and elasticity | the ones of GTAP 6.2, plus `OLIG`, `CVR` and `SCAL` | the four headers |
| The labels are the ones of the model | yes, in the order of `sets.har` | yes, in the order of `sets.har` | yes, in the order of `sets.har` | yes |
| Every value is a number | yes | yes | yes | yes |
| Signs | not negative, except saving, subsidies and net taxes | not negative, except saving | not negative, except saving | not negative |
| The data balance | costs and sales of an activity; supply and uses of a good; imports and their uses; cif and fob; transport margins; world saving and investment; income and spending of a region | imports and their uses; cif and fob; transport margins; saving and imports of a region against its investment and exports | the ones of GTAP 6.2 | costs and sales of a sector; no import is exported |
| Largest gap allowed | 0.01 % of the flow | 0.01 % of the flow | 0.01 % of the flow | 0.001 in the unit of the data, as in `simple.tab` |

A GTAP 7 base in GDX has the same checks. GDX writes the label of each cell, so instead of the
order of the labels, the check is that every cell is in the sets.

The same base gives the same parameters from the two formats. HAR says in `default.prm` which
factors move between activities. GDX says it in its file of sets, so keep `sets-9x10.gdx` next to
`basedata-9x10.gdx`: without it, equilibria goes by the name of the factor (land moves in part,
natural resources are fixed).

No check sees a wrong number that keeps the
data in balance. In the GTAP models, one that is wrong only before or after tax changes the
tax rate and nothing else.

## What `equilibria doctor` checks

The checks above look at the file. `equilibria doctor MODEL DATA` goes further: it
calibrates the model on the data, solves it, and looks at the result. Run it before you
trust a result on your own data.

| Check | What must be true | simple_open | MANAGE-WB | GTAP 7, GTAP 6.2, GTAPCOUR | SIMPLE |
|---|---|---|---|---|---|
| calibration | the data are an equilibrium: the equations hold (3e-5) and solving moves nothing (0.01 %) | yes | not measured: the next year adds capital, debt and population | yes | yes |
| solution | every equation holds (1e-6) after a shock | tariffs +10 % | tariff rates x1.1 | tariffs +10 % | import prices +10 % |
| walras | the equation left out holds too (1e-7 of income) | the market of the numeraire factor | the balance left out | the market left out; in 6.2 and GTAPCOUR, world saving equals net investment | GDP by expenditure equals GDP by income |
| homogeneity | with the numeraire 10 % higher, prices rise 10 % and quantities stay (1e-5) | yes | not measured: last year's debts are fixed amounts of money | yes | yes |

**`doctor` does not have PEP yet.** For PEP there are the checks of the load, and the
comparison with GAMS in {doc}`pep_quickstart`, Step 4.

With no model, `equilibria doctor` checks the installation instead ({doc}`installation`).
What to do when a check fails is in {doc}`gtap_quickstart`.

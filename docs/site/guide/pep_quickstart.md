# PEP — from zero to a solved shock

The PEP (Politique Économique et Pauvreté) template implements the
PEP-1-1 v2.1 single-country CGE model. Its engine is `pep_pyomo`, a Pyomo
port that reproduces the GAMS reference cell by cell (see the
{doc}`PEP coverage matrix <pep_coverage_matrix>`).

This guide covers:

1. Calibrating from the reference SAM.
2. Solving the baseline.
3. Running the reference shock (SIM1).
4. Checking the result against GAMS.

## Prerequisites

```bash
pip install -e ".[pyomo,ipopt,excel]"
```

The baseline solves as an NLP with IPOPT. Shocks solve as an MCP with PATH
through `path-capi-python`: install it in the same environment or point
`EQUILIBRIA_PATH_CAPI_SRC` at its `src` directory, as described in
{doc}`path_capi`.

## Step 1 — Calibrate

The calibrator reads the SAM and the elasticities (`VAL_PAR.xlsx`) and
returns a `PEPModelState` with every calibrated parameter and benchmark level.
The reference data ships inside the package:

```python
from pathlib import Path

import equilibria.templates
from equilibria.templates.pep_calibration_unified import PEPModelCalibrator

data = Path(equilibria.templates.__file__).parent / "reference" / "pep2" / "data"
state = PEPModelCalibrator(
    sam_file=data / "SAM-V2_0.gdx", val_par_file=data / "VAL_PAR.xlsx"
).calibrate()

print("Sectors:   ", state.sets["J"])
print("Households:", state.sets["H"])
# Sectors:    ['agr', 'ind', 'ser', 'adm']
# Households: ['hrp', 'hup', 'hrr', 'hur']
```

To use your own SAM, pass its paths the same way: to `PEPModelCalibrator` for a GDX, or to
`PEPModelCalibratorExcel` (`equilibria.templates.pep_calibration_unified_excel`) for an Excel
file. If it has sectors, goods or agents of its own, use `PEPModelCalibratorDynamic` or
`PEPModelCalibratorExcelDynamic` (`equilibria.templates.pep_calibration_unified_dynamic`),
which take the sets from the SAM.

A SAM with wrong data stops there, with an error that says what to fix:

```text
ValueError: my_sam.xlsx: the data are wrong
  - I.AGR does not balance: it receives 44,289.2 and pays 44,262, 27.15 apart
  - J.AGR does not balance: it receives 51,422 and pays 51,449.2, 27.15 apart
  - one wrong cell explains both: I.AGR <- J.AGR is too large, or J.AGR <- I.AGR too small, by 27.15
```

It checks that the accounts the model reads are there, that each account receives what it
pays (within 0.01 %), and that sales, purchases, wages and trade are not negative. It cannot
see a wrong number that keeps the SAM in balance.

(sam-pep)=
## The SAM behind it

This is `SAM-V2_0`, the example of PEP, added up to a few accounts. The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/pep.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:pep -->

| receives ↓ pays → | ACT | COM | FAC | HHD | ENT | GOV | TAX | INV | STK | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `J` |  | 135.7 |  |  |  |  |  |  |  |  | 135.7 |
| **COM** commodities: `I`, `X` | 48.7 | 0.3 |  | 76.1 |  | 15.4 |  | 16.8 | -0.7 | 21.7 | 178.3 |
| **FAC** factors: `L`, `K` | 86.9 |  |  |  |  |  |  |  |  |  | 86.9 |
| **HHD** households: `AG.HRP`, `AG.HUP`, `AG.HRR`, `AG.HUR` |  |  | 75.4 |  | 3.5 | 0.3 |  |  |  |  | 79.2 |
| **ENT** enterprises: `AG.FIRM` |  |  | 9.7 | 0.0 |  | 0.0 |  |  |  |  | 9.8 |
| **GOV** government: `AG.GVT` |  |  |  | 0.5 | 0.2 |  | 17.4 |  |  |  | 18.0 |
| **TAX** taxes: `AG.TI`, `AG.TM`, `AG.TD`, `AG.`factor | 0.1 | 13.0 |  | 1.9 | 2.4 |  |  |  |  |  | 17.4 |
| **INV** saving and investment: `OTH.INV` |  |  |  | 0.7 | 3.0 | 2.3 |  |  |  | 10.1 | 16.1 |
| **STK** stocks: `OTH.VSTK` |  |  |  |  |  |  |  | -0.7 |  |  | -0.7 |
| **ROW** rest of the world: `AG.ROW` |  | 29.3 | 1.8 | 0.0 | 0.7 | 0.1 |  |  |  |  | 31.8 |
| **Total** | 135.7 | 178.3 | 86.9 | 79.2 | 9.8 | 18.0 | 17.4 | 16.1 | -0.7 | 31.8 |  |

<!-- /sam -->

What to look at:

- **Institutions are the detail of this SAM.** It has four households, a firm, a government
  and the rest of the world, and they pay each other: dividends, transfers and income
  taxes. The rows HHD, ENT and GOV show it.
- **Exports are accounts of their own.** A sector `J` sells to `I` for the domestic market
  and to `X` for exports, at two prices. In the table both are COM.
- **Taxes are agents `AG`.** `AG.TI` is the tax on goods, `AG.TM` the tariffs and `AG.TD` the
  income tax. A payroll tax has the name of its factor: `AG.USK` is the one on `L.USK`.
- **Two taxes skip those accounts in the file:** the ones on production (`J`) and on exports
  (`X`) go straight to `AG.GVT`. The table puts them in TAX. The one on production is
  negative in this SAM, a subsidy, and almost cancels the payroll taxes in the cell TAX, ACT.
- **Stocks can fall.** `OTH.VSTK` is negative here, and it is a valid cell.

| Cells in the file (row ← column) | What the model reads |
|---|---|
| `L ← J`, `K ← J` | wages and payments to capital, by sector |
| `I ← J` | intermediate inputs |
| `J ← I`, `J ← X` | domestic sales and exports, at basic prices |
| `I ← I`, `I ← X` | trade margins |
| `AG ← L`, `AG ← K` | who owns the factors |
| `AG ← AG` | transfers and income taxes |
| `I ← AG` | consumption |
| `AG.ROW ← I`, `X ← AG.ROW` | imports and exports |
| `OTH.INV ← AG`, `I ← OTH.INV`, `I ← OTH.VSTK` | saving, investment and stocks |

The calibrator checks this SAM before it uses it (the list is at the end of Step 1). `equilibria
doctor` does not have PEP yet.

## Step 2 — Solve the baseline

`build_pep_model` builds the Pyomo model from the calibrated state;
`solve_pep` solves it. `form="nlp"` is the GAMS CNS form, solved with IPOPT.

```python
from pyomo.environ import value

from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
from equilibria.templates.pep_pyomo.pep_pyomo_solver import solve_pep

m = build_pep_model(state, variant="base", form="nlp")
res = solve_pep(m)
print(res.code, res.message)
print("GDP_BP", round(value(m.GDP_BP), 1))
# 1 feasible-at-seed (no re-solve)
# GDP_BP 46707.0
```

The benchmark reproduces the SAM, so the calibrated point already solves the
system and `solve_pep` stops there. `res.code == 1` means solved;
`res.max_residual` is the largest equation residual.

## Step 3 — Run the reference shock (SIM1)

SIM1 is the shock of the GAMS reference: a 25 % cut of the export tax rate,
`ttix.fx(i) = ttixO(i)*0.75`. `apply_sim1_export_tax_cut` scales that rate in
the calibrated state, and the model built from it carries the new rate. It
**changes the state in place**, so shock a copy and keep the original for
other runs.

Solve counterfactuals as an MCP (`form="mcp"`), the form the parity gate
checks against GAMS's own SIM1:

```python
import copy

from equilibria.templates.pep_pyomo.pep_pyomo_scenarios import apply_sim1_export_tax_cut

shocked = apply_sim1_export_tax_cut(copy.deepcopy(state), factor=0.75)
m1 = build_pep_model(shocked, variant="base", form="mcp")
res1 = solve_pep(m1)
print(res1.code)
print("GDP_BP", round(value(m1.GDP_BP), 1))
print("LEON ~ 0:", abs(value(m1.LEON)) < 1e-4)
# 1
# GDP_BP 46748.2
# LEON ~ 0: True
```

`46748.2` is GAMS's `GDP_BP` for SIM1. `LEON` is the Walras slack: zero
means the shocked point is an equilibrium. Measured on 2026-10-28, the NLP
form with the same shock converges to a point with `LEON = 2663.9`, which is
not an equilibrium; use the MCP form for shocks.

## Step 4 — Check against GAMS

The parity gates are pytest tests:

```bash
uv run pytest tests/templates/pep_pyomo/test_pep_pyomo_solve.py
```

They check that the benchmark holds in 95 of the 96 equation families (the
one exception is a documented imbalance of the reference data), that the NLP
and MCP forms land on the same point, and that the MCP matches the GAMS-native
MCP for the base and SIM1. The two MCP-vs-GAMS tests read
`Results_mcp.gdx` and `Results_mcp_sim1.gdx`, which are not in the repository
yet, so they skip unless you produce them with GAMS. The measured results are
in the {doc}`PEP coverage matrix <pep_coverage_matrix>`.

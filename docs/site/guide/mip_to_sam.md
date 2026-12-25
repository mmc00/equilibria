# MIP → SAM pipeline

`equilibria.sam_tools` converts a raw input-output / MIP (Matrix of
Intermediate Production) table into a balanced Social Accounting Matrix.
The conversion is a sequence of transformation steps that each record their
own balance statistics, so you can audit exactly where flows were created or
rebalanced. A default run records 14 steps: the ones below, between an
initial and a final validation.

## Pipeline overview

| Step | Purpose |
|------|---------|
| `mip_balance_gras` | Reconcile the raw MIP (GDP and intermediate-use identities) before classifying it. |
| `normalize_mip_accounts` | Re-classify raw `RAW.*` rows/cols into `I` (commodities), `J` (sectors), `VA`, `IMP`, `FD` (final demand). |
| `disaggregate_va_to_factors` | Split `VA` aggregate into labour `L` and capital `K` using configurable shares. |
| `create_factor_income_distribution` | Route factor income to institutional accounts (`AG.hh`). |
| `create_household_expenditure` | Convert `FD.HH` columns into household consumption rows `AG.hh → I`. |
| `create_government_flows` | Build `gvt`, `ti`, `tm` accounts (taxes, transfers, government consumption). |
| `create_row_account` | Attach a Rest-of-World account from import rows. |
| `create_make_matrix` | Add the diagonal J → I closure for sectoral production. |
| `create_investment_account` | Place investment and savings flows. |
| `create_x_block` | Attach the export/X block. |
| `convert_exports` | Re-route `FD.EXP` columns into the `X` aggregate. |
| `balance_ras` | Final iterated GRAS balance using `(row_sum + col_sum) / 2` targets. |

## One-shot conversion

The simplest entry point is :func:`equilibria.sam_tools.run_mip_to_sam`,
which loads the MIP, runs every step, balances the SAM, and returns a
result object with both the final SAM and the per-step report.

```python
from pathlib import Path
from equilibria.sam_tools import run_mip_to_sam

# A 3-sector MIP shipped with the tests; point this at your own file.
result = run_mip_to_sam(
    Path("data/sam_tests/simple_mip.xlsx"),
    va_factor_shares={"L": 0.65, "K": 0.35},
    ras_max_iter=200,
    output_path=Path("out/my_sam.xlsx"),
    report_path=Path("out/my_sam_report.json"),
)

print(f"Steps run: {len(result.steps)}")
print(f"Final balance: {result.steps[-1]['balance']['max_row_col_abs_diff']:.2e}")
```

A complete runnable version of this snippet (with output) lives in the
{doc}`example gallery <../gallery/example_mip_to_sam>`.

## Calling individual transforms

When you need fine-grained control — e.g. for diagnostic comparisons or
to inject a custom step — call the transforms directly. Each one mutates
the `MIPRawSAM` in place and returns a small report dict.

```python
from equilibria.sam_tools.mip_raw_excel import MIPRawSAM
from equilibria.sam_tools.mip_to_sam_transforms import (
    normalize_mip_accounts,
    disaggregate_va_to_factors,
    create_factor_income_distribution,
)

sam = MIPRawSAM.from_mip_excel("data/sam_tests/simple_mip.xlsx")

normalize_mip_accounts(sam, {})
disaggregate_va_to_factors(sam, {"va_factor_shares": {"L": 0.65, "K": 0.35}})
create_factor_income_distribution(sam, {})

# ... run the rest of the pipeline ...
```

## SAM convention

`equilibria` follows the convention `df.loc[receiver_row, payer_col]` —
**rows receive, columns pay**. Whenever you write your own transforms,
keep this orientation; the post-step balance check compares row sums to
column sums.

## Balance a table yourself

Every method is used in the same way, on a SAM and on a MIP:

```python
import numpy as np
from equilibria.sam_tools import GRAS, Sam

accounts = [("A", "farm"), ("A", "home"), ("A", "bank")]
flows = np.array([[0.0, 80.0, -5.0], [70.0, 0.0, 12.0], [0.0, 10.0, 0.0]])
result = GRAS().balance(Sam.from_matrix(flows, accounts, accounts))

result.table  # the balanced copy, a Sam
print(f"gap before {result.gap_before:.1f}, after {result.gap_after:.0e}")
```

A MIP goes in the same place, as the `MIPData` that `load_mip_excel` returns:
`GRAS().balance(mip)`.

| Method | What it does with a cell | When |
|---|---|---|
| `RAS` | multiplies it by the factors of its row and its column | no negative cells |
| `GRAS` | the same, and divides it when it is negative | negative cells, such as a fall in stocks |
| `FilledRAS` | the same as RAS, with a tiny number in the empty cells | an empty cell may get a flow |
| `IPFP` | the same as RAS, on the cells that a mask allows | some flows must stay at zero |
| `SignedRAS` | multiplies the negative cells too | to repeat results of `gras_balance` |

Where each one comes from, and the code with the same formula:

| Method | Origin | Same formula or numbers in |
|---|---|---|
| `RAS` | Stone and Brown (1962); [Bacharach (1965)](https://doi.org/10.2307/2525582) | `ras` of the R package [ioanalysis](https://github.com/cran/ioanalysis) |
| `GRAS` | [Junius and Oosterhaven (2003)](https://doi.org/10.1080/0953531032000056954), in the form of [Lenzen, Wood and Gallego (2007)](https://doi.org/10.1080/09535310701698613) and [Temurshoev, Miller and Bouwmeester (2013)](https://doi.org/10.1080/09535314.2012.746645) | two published examples; [riot](https://github.com/zauster/riot), [argentina-transport](https://github.com/oi-analytics/argentina-transport), [amrofi/gras](https://github.com/amrofi/gras), [ICIO-PPP-GRAS](https://github.com/ooopiea/ICIO-PPP-GRAS) |
| `IPFP` | [Deming and Stephan (1940)](https://doi.org/10.1214/aoms/1177731829) | [ipfn](https://github.com/Dirguis/ipfn), [mipfp](https://github.com/cran/mipfp) |
| `FilledRAS` | RAS; the option `entropy` of the MIP functions | not a published method |
| `SignedRAS` | `cge_babel` | not a published method |

The cross entropy of [Robinson, Cattaneo and El-Said
(2001)](https://doi.org/10.1080/09535310120026247) is not here. It works on the column
coefficients and not on the flows, and gives other numbers than RAS; its code is the model
`cesam` of the GAMS library.

In a SAM each account ends with the average of what it receives and what it pays. In a MIP
the production, the imports and the value added stay: `Z_d` is scaled and `F_d` is what is
left of each product. A table that cannot be balanced is an error that names the accounts.

## Troubleshooting

* **`max_row_col_abs_diff` does not converge** — the source MIP is
  square-padded with zero rows/columns that should not exist; check the
  fixture against `MIPRawSAM.from_mip_excel(..., debug=True)` and either
  trim the padding or rebalance the inputs.
* **Negative GRAS targets** — `gras_balance` accepts negative entries,
  but the iterated outer loop in `_final_balance_normalized_sam` averages
  row and column sums; if any target stays negative the iteration stalls.
  The fix is usually to inspect which sub-step introduced a negative
  flow (look for `total_distributed < 0` in the report).

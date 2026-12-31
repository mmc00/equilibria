# GTAP CGE Template (Standard GTAP 7)

Complete GTAP CGE model implementation following the GTAP Standard 7 specification with 9×10 database.

## Overview

This template provides a full multi-regional CGE model based on the GTAP (Global Trade Analysis Project) Standard 7 model. It includes:

- **Multi-regional trade**: CET exports + CES Armington imports with bilateral flows
- **Production**: Nested CES technology with value-added and intermediates
- **Demand**: Private consumption, government, and investment
- **Factor markets**: Mobile and sector-specific factors
- **Global savings**: Endogenous investment allocation
- **Taxes**: Production, consumption, trade, and factor taxes

## Quick Start

The public door is `equilibria.gtap`:

```python
from equilibria.gtap import ClosureConfig, Exercise, GTAP, gtap_static, load, results, shock

params, closure = load("nus333"), ClosureConfig.gtap_default()
ex = Exercise(
    GTAP(params, closure, residual_region="ROW"),
    gtap_static("gtap", solve_check=True),
    shock=shock({"tms": {("MFG", "USA", "ROW"): 10.0}}, params, closure),
)
ex.run()
results(ex)  # EV, real GDP and trade by region
```

`GTAP(..., backend="family")` runs the same model on JAX. The guide is in
[`docs/site/guide/`](../../../../docs/site/guide/).

## Model Structure

### Sets
- **r**: Regions (e.g., EUR, USA, CHN, BRA, IND)
- **i**: Commodities/goods (e.g., agr, food, mfg, srv, ene)
- **a**: Activities/sectors (alias of i)
- **f**: Factors (lnd, skl, unsk, cap, nrs)
- **mf**: Mobile factors (subset)
- **sf**: Sector-specific factors (subset)
- **m**: Transport modes (air, sea, road, rail)

### Parameters

#### Elasticities
- `esubva`: CES elasticity between VA and intermediates
- `esubd`: CES elasticity between domestic and imported (top Armington)
- `esubm`: CES elasticity across import sources (bottom Armington)
- `omegax`: CET elasticity between domestic sales and exports
- `omegaw`: CET elasticity across export destinations
- `etrae`: CET elasticity for factor mobility

#### Benchmark Values (from SAM)
- `vom`: Output at market prices
- `vfm`: Factor payments
- `vdfm/vifm`: Domestic/imported intermediate demand
- `vpm/vgm/vim`: Private/gov/investment demand
- `vxmd`: Exports (FOB)
- `viws/vims`: Imports (CIF/tariff-inclusive)

#### Tax Rates
- `rto`: Output tax
- `rtf`: Factor tax
- `rtms`: Import tariff
- `rtxs`: Export subsidy (negative = tax)

### Equation Blocks

1. **Production Block**: Technology nests, factor demands, output allocation
2. **Trade Block**: CET exports, CES Armington, bilateral trade, transport margins
3. **Demand Block**: Private consumption, government, investment (CES/CDE)
4. **Factor Block**: Mobile vs sluggish factor markets
5. **Income Block**: Regional income, tax revenues
6. **Investment Block**: Global savings allocation mechanism
7. **Market Clearing**: Walras conditions

## Closures

### Standard GTAP (`gtap_standard`)
- Fixed: Taxes, technology, factor endowments
- Endogenous: Savings, investment, prices, quantities
- Numeraire: World price index (pnum = 1.0)

### Trade Policy (`trade_policy`)
- Allows import/export tax changes
- Useful for tariff/subsidy simulations

### Full Model (`gtap_full`)
- All equations active
- Full closure flexibility

### Single Region (`single_region`)
- Fixes world prices
- For single-country analysis

## Solvers

### IPOPT (Default)
- Interior Point OPTimizer
- For CNS (Constrained Nonlinear System)
- Good for large models
- Handles bounds well

### PATH (Optional)
- Mixed Complementarity Problem solver
- For MCP formulation
- Requires PATH installation

## Calibration

Share parameters are calibrated from benchmark SAM:
- Production shares: `p_gx`, `p_ax`
- Armington shares: `p_alphad`, `p_alpham`
- Trade shares: `p_amw`, `p_gw`
- Factor shares: `p_gf`

## Shocks

`Exercise(..., shock=...)` takes the instruments of the ShockBlock (`imptx`, `aft`,
`lambdaf`...). `equilibria.gtap.shock` writes them from GEMPACK names (`tms`, `to`,
`qe`...) and checks each cell before the model is built.

## Welfare Decomposition

`equilibria.gtap.welfare_decomposition` splits the equivalent variation of each region
into taxes, endowments, technology, population, terms of trade and investment-saving,
with GEMPACK's formulas (`gtapv7.tab` section 11-5). `welfare_decomp.py` holds the
formulas; the guide shows how to run it and how it compares with GEMPACK:
[`docs/site/guide/welfare_decomposition.md`](../../../../docs/site/guide/welfare_decomposition.md).

## Validation

Run parity checks against GAMS baseline:

```python
from equilibria.templates.gtap import GTAPParameters

params = GTAPParameters()
params.load_from_gdx("asa7x5.gdx")

is_valid, errors = params.validate()
if is_valid:
    print("✓ Parameters are valid")
else:
    print("Validation errors:", errors)
```

## Testing

```bash
# Run GTAP-specific tests
python -m pytest tests/templates/gtap/ -v

# Run with coverage
python -m pytest tests/templates/gtap/ --cov=equilibria.templates.gtap
```

## Data Sources and References

### GTAP Standard 7 (9×10 Database)
- **Location**: `$EQUILIBRIA_CGE_BABEL_DIR/standard_gtap_7/`
- **Base Data**: `basedata-9x10.gdx` (167KB) - SAM and benchmark values
- **Parameters**: `default-9x10.gdx` (9.2KB) - Elasticities (CES, CET, Armington)
- **Sets**: `sets-9x10.gdx` - Regions, commodities, activities, factors
- **Results**: `COMP.gdx` / `COMP.csv` - Simulation results

### Model Files
- **Main**: `comp.gms` - Simulation driver
- **Model**: `model.gms` - Equation definitions
- **Data**: `getData.gms` - Data loading
- **Calibration**: `cal.gms` - Parameter calibration

### Database Dimensions (9×10)
- **9 Regions**: Oceania, EastAsia, China, SEAsia, SAsiaRofW, LatinAmer, MENAfrica, SSAfrica, RestofWorld
- **9 Commodities**: c_Crops, c_MeatLstk, c_Extraction, c_ProcFood, c_TextWapp, c_LightMnfc, c_HeavyMnfc, c_Util_Cons, c_TransComm
- **9 Activities**: a_Crops, a_MeatLstk, a_Extraction, a_ProcFood, a_TextWapp, a_LightMnfc, a_HeavyMnfc, a_Util_Cons, a_TransComm
- **5 Factors**: Land, UnSkLab, SkLab, Capital, NatRes

### External References
- GTAP Database: [https://www.gtap.agecon.purdue.edu/](https://www.gtap.agecon.purdue.edu/)
- GTAP 7 Documentation: Released 2008, base year 2004
- GAMS Documentation: [https://www.gams.com/](https://www.gams.com/)

## Implementation Notes

1. **GDX Reading**: Uses `equilibria.babel.gdx.reader` for native GDX file reading
2. **Pyomo**: All equations built as Pyomo model (sets, params, vars, constraints)
3. **Warm Start**: Variables initialized at benchmark (1.0) for faster convergence
4. **Scaling**: Automatic scaling of variables and equations
5. **Bounds**: Economic bounds applied (positive variables, etc.)

## Parity Testing (Python vs GAMS)

`uv run python scripts/gtap/run_parity_gates.py` compares the model with the GAMS and
GEMPACK runs recorded under `data/`. To find where a cell diverges, use
`scripts/parity/triage.py`.

## Future Enhancements

- [ ] Melitz module (heterogeneous firms)
- [ ] Dynamic recursive mode
- [ ] Energy/environmental extension (GTAP-E)
- [ ] MyGTAP module (household heterogeneity)
- [ ] Sub-regional modeling (NUTS2)
- [x] Welfare decomposition (GEMPACK's, see `docs/site/guide/welfare_decomposition.md`)
- [ ] Sensitivity analysis
- [x] GAMS parity testing system

## License

Same as equilibria project.

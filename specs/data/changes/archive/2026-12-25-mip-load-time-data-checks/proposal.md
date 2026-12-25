# MIP: wrong data do not load, and the method that is asked for balances

## Why

`run_mip_to_sam` took `balancing_method` and only wrote its name in the report: five options gave
the same SAM, to the last digit. The report also said that GDP had no error, from a formula that
is always zero.

`load_mip_excel` could not read a real MIP. In the one of Bolivia it took the imports as
products, and other sheets loaded with two sectors as value added. The production it computed
left out the imported inputs. Both readers took text as zero or failed with an error of numpy.

## What changes

- `sam_tools/mip_loader.py`, `sam_tools/mip_raw_excel.py`: the checks of the sheet, and the
  balance as a warning, as in IEEM. The combined sheet finds the imports by their names. The
  production has the imported inputs: 86,538 in the MIP of Bolivia, as in its own total.
- `MIPData.balance_as`: the options of `run_mip_to_sam`. `sut_ras` and `entropy` first scale the
  final demand to what the industries leave, so that the cost of an industry does not move.
- `sam_tools/api.py`: the step `mip_balance_*` balances, and the last step uses GRAS where it
  used `SignedRAS`, and stops when it does not reach a balance.

The result changes when the MIP does not balance. With the MIP of Bolivia in 10 sectors, half of
the cells of more than 0.1 % of the largest one change by more than 2.6 % with `gras`, and
investment goes from 6,914 to 7,295. With `none` it stays at 6,922. A MIP that balances gives the
SAM it gave.

Not here: `product_tax_rates` never did anything and now warns. `ras_type` does nothing either.
`balance_mip_*` give the numbers they gave.

## Issues

MAR-330.

## Impact (areas, ADRs)

`data`. No ADR: it follows ADR-0015.

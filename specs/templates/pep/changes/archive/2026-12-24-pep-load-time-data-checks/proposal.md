# PEP: a wrong SAM does not calibrate

## Why

The calibration asks the SAM for cells by label and takes a missing cell as zero. A SAM out
of balance, with a wrong sign, or with other sector labels calibrated without a word, and a
GDX with no readable SAM gave a model with a GDP of zero. `qa/sam_checks.py` finds some of
this, but only some scripts call it, and it is optional there.

## What changes

- `babel/sam_checks.py`: what any SAM must satisfy (balance, numbers, no repeated account).
- `templates/pep_data_checks.py`: the accounts, sets and signs of PEP. The six calibrators
  read the SAM in one method, `_load_sam`, and are checked in one place.
- The limit is the one of the GTAP bases, 1e-4 of the account. The good SAMs balance to
  8e-14 or exactly, and PEP's calibration already puts a gap up to 1e-4 in savings.
- `unique_elements` is gone from `load_sam_4d`, `load_pep_sam` and `SAM4DLoader`. It was on by
  default, dropped the second account of the same name and moved the cells after it to
  other accounts: the wages of agriculture were read as paid by food.
- `load_bundled("pep")` reads the Excel SAM and works. It wrote a GDX with wrong column
  labels and calibrated zeros.

Not here: the Excel MIP, IEEM, MANAGE, SIMPLE and the GDX route of GTAP v7.

## Issues

MAR-330 (formats 1 and 2 of 10).

## Impact (areas, ADRs)

`templates/pep` (its first specification) and `data`. No ADR.

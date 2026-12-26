# One SAM class

## Why

Three classes held a SAM (`SAM`, `Sam`, `SAM4D`), and a SAM read with one could not be used
where another was asked for. Two of the names differed only in capitals. 1.0.0 fixes the
public names, so this is the moment to leave one.

## What changes

- `SAM` (`babel/sam.py`) takes accounts with one label or with a category and a name.
- `Sam`, `SAM4D` and `SAM4DLoader` are removed with no alias. `SamTable` is `SAMTable`.
- `SAM.balance("ras")` is removed: it returned a SAM that did not balance and said nothing.
- The accounts and the cells of a PEP sheet are read in one place (`SAMSheet`), which the
  export to Excel uses too.

No number changes. Compared with the code before: the PEP, IEEM and MIP files of the
repository read, converted, balanced and exported, and the PEP calibration.

Not here: the seven readers stay as they are, except that they return a `SAM`.

## Issues

MAR-268.

## Impact (areas, ADRs)

`data`, `templates/pep`, and `blocks`: `CalibrationData` and the `Government` block looked for
the joined name (`AG_GVT`) in the table, and take it from `SAM.names` now. ADR-0016.

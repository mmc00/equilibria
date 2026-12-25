# templates/pep context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `src/equilibria/templates/pep_calibration_*.py`: a cell that is not in the SAM is read as
  zero, with no error. What must be there is checked in `pep_data_checks.py`.

## Commands

```bash
uv run pytest tests/templates tests/qa -q -m "not gams and not slow" -k pep
```

## Risks

- The sets are those of PEP V2.0 unless the calibrator is a dynamic one.
- `SAM-CRI-gams.xlsx` is a raw SAM: it does not balance and must go through
  `transform_sam_to_pep_compatible` first. `SAM-CRI-gams-fixed.xlsx` balances.

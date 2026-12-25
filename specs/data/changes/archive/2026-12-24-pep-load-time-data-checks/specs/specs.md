## ADDED Requirements

### Requirement: A SAM read from Excel keeps each cell in its account
Source: MAR-330, change pep-load-time-data-checks

`load_sam_4d` must give each value the row and column account it has in the sheet. It must
raise a `ValueError` that names the file when an account appears twice, when a cell has
text, and, unless `check=False`, when an account does not balance.

- WHEN a good and a sector share a name (`I.AGR`, `J.AGR`) THEN both are kept.
- WHEN a raw SAM is read with `check=False` THEN its gaps do not stop the load.

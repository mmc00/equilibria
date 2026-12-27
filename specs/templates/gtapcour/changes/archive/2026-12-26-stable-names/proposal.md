# Regular names before 1.0.0

## Why

ADR-0017 fixes a list of public names for 1.x. Four templates did not follow the rule for
acronyms, and `run_` said nothing in `run_mip_to_sam`.

## What changes

`Gtapcour` is `GTAPCOUR`, and so are the classes that start with it.

No behavior changes. The old names are removed with no alias.

## Issues

None: the second point of the list for 1.0.0.

## Impact (areas, ADRs)

`templates/gtapcour`. ADR-0017.

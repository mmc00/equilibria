# Regular names before 1.0.0

## Why

ADR-0017 fixes a list of public names for 1.x. Four templates did not follow the rule for
acronyms, and `run_` said nothing in `run_mip_to_sam`.

## What changes

`run_mip_to_sam` is `mip_to_sam` and `run_ieem_to_pep` is `ieem_to_pep`.

No behavior changes. The old names are removed with no alias.

## Issues

None: the second point of the list for 1.0.0.

## Impact (areas, ADRs)

`data`. ADR-0017.

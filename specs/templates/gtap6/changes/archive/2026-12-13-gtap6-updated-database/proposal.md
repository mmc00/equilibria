# The updated GTAP 6 database

## Why

A second shock that starts where a first one ended (MAR-290 part 4) reads
the database the first one left, as GEMPACK's `updated file gtapdata`.
gtap6 computed those values only to compare them with GEMPACK's
`updated.har`; it could not write them.

## What changes

- `gtap6.updated` holds the 24 value headers and how each is read off a
  solved state (moved from `gtap6.parity`, which imports them).
- `write_updated_database` writes a database folder for the next period:
  the source's files, with the given headers of `basedata.har` replaced and
  every other header copied.

## Issues

MAR-290 (part 4), with change gtapcour-consecutive-periods.

## Impact (areas, ADRs)

`templates/gtap6`. Relies on ADR-0006, ADR-0010. Creates no ADR.

## ADDED Requirements

### Requirement: The updated database of a run
Source: change gtap6-updated-database, MAR-290

`gtap6.updated.write_updated_database` must write a database folder that
`load_gtap6` reads: the source folder's other files copied, and its
`basedata.har` with the given headers replaced (reshaped to the stored
header) and every other header copied; a value that names no header, or has
another number of cells, must raise. The 24 value headers read off a solved
state must be the ones the parity compares against GEMPACK's `updated.har`.

## MODIFIED Requirements

## REMOVED Requirements

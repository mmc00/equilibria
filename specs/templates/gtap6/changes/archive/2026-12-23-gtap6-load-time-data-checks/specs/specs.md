## ADDED Requirements

### Requirement: A wrong base does not load
Source: MAR-330, change gtap6-load-time-data-checks

`load_gtap6` must raise one `ValueError` that names the file and lists every problem it
finds in it, before any calibration, when a set is missing or empty or a margin is not a
good; when a header the model needs is missing, has another size or other labels than
`sets.har`, is not a number, or has a sign it cannot have; or when an identity of the flows
is off by more than 0.01 % of the account and more than 1,000 dollars. The identities are
imports and their uses, cif and fob values, transport margins, and a region's saving,
depreciation and imports against its investment and exports. For each one, the message
must give the worst cell, both sides and the gap.

- WHEN a base recorded in `data/gtap6/`, or the updated base of a recorded GEMPACK run, is
  loaded THEN it passes.
- WHEN one flow of an identity is 1 % off THEN the load fails and names the account and
  the cell.
- WHEN a flow is wrong only before or after tax THEN it loads, at another tax rate; so
  does a wrong domestic sale, because the base has no value of output to compare with.

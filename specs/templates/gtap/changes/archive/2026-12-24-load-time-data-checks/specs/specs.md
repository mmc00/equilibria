## ADDED Requirements

### Requirement: A wrong base does not load
Source: MAR-330, change load-time-data-checks

`GTAPParameters.load_from_har` must raise one `ValueError` that names the file and lists
every problem it finds in it, before any calibration, when a set is missing or empty; when
a header the model needs is missing, has another size or other labels than `sets.har`, is
not a number, or has a sign it cannot have; or when an identity of the flows is off by more
than 0.01 % of the account and more than 1,000 dollars. The identities are costs and sales
of an activity, supply and uses of a commodity, imports and their uses, cif and fob values,
transport margins, world saving and investment, and regional income and spending. For each
one, the message must give the worst cell, both sides and the gap.

- WHEN a base recorded in `data/gtap7/`, or the updated base of a recorded GEMPACK run, is
  checked THEN it passes.
- WHEN one flow is 1 % off THEN the load fails and names the account and the cell.
- WHEN a flow is wrong only before or after tax THEN it loads: it balances, at another
  tax rate.

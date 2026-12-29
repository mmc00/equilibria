## ADDED Requirements

### Requirement: Tiny activities can be left out of a base
Source: change drop-tiny-activities, MAR-370

`load(source, drop_below=x)` must leave out every activity that sells less than `x` million
dollars, with what is left without a supplier or a buyer, and move the other flows as little as
possible for their size so that every account of the load-time data check holds. The check must
run again on the result. Tax rates must not move, and a warning must list what was dropped and
the largest relative move of a flow over 1 million dollars. Without `drop_below` the base must
load as it is.

- WHEN the accounts do not hold after the drop THEN the base does not load.
- WHEN no activity is under the limit THEN no flow changes.
- WHEN a flow would change sign THEN it is an error that asks for a lower limit.

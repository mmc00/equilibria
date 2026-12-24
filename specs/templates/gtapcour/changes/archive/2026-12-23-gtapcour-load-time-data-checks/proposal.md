# GTAPCOUR: a wrong base does not load

## Why

`CVR` and `SCAL` are over the oligopoly goods only, read by position. With another good
marked in `OLIG`, each row belonged to the wrong good and nothing said so.

## What changes

- `load_gtapcour` gets GTAP 6's checks through `load_gtap6`, and checks that `CVR` and
  `SCAL` are over the goods `OLIG` marks.
- The calibration names the cell whose `CVR` is not below the perceived elasticity.

## Issues

MAR-330 (format 9 of 10).

## Impact (areas, ADRs)

`templates/gtapcour`. No ADR.

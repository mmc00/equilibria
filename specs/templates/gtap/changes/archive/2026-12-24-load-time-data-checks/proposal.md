# GTAP v7: a wrong base does not load

## Why

The loader takes cells by position and skips a header it does not find. A base that does
not balance, lacks a header or has its regions in another order loaded without a word, and
showed up later as a check that leaves the data or as a strange result.

## What changes

- `gtap_data_checks.py` checks the sets, the flows and the elasticities as
  `GTAPParameters.load_from_har` reads them, and stops with one error that lists what is
  wrong.
- The tolerance was measured first, on 18 good bases and the 162 updated bases of the
  recorded GEMPACK runs. Above 1,000 dollars, the worst gap is 1.2e-5 of its account; the
  limit is 1e-4.

Not here: the GDX route (`load_from_gdx`), and the other nine formats of MAR-330.

## Issues

MAR-330 (format 7 of 10).

## Impact (areas, ADRs)

`templates/gtap`. No ADR. `equilibria doctor gtap FOLDER` now stops at the load on data
that do not balance; its calibration check still covers parameters changed after the load.

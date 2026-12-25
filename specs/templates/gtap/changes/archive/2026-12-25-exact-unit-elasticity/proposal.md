# GTAP v7: the named closures solve an elasticity of 1 exactly

## Why

`gtap_default()` is RunGTAP's default closure, but it solved the elasticities of exactly 1
(`ESUBG`, `ESUBS`) at 1.01, as the GAMS model of 2018 does. GEMPACK solves them at 1. On the
34 recorded Burfisher runs that `replicate()` can express, 20 cells were out of tolerance with
1.01 and none with 1.

## What changes

- `gtap_default()`, `unemp()` and `gtap7_gempack` set `unit_sigma="gempack"`.
- `GTAPClosureConfig()` keeps `unit_sigma="gams"`: the recorded GAMS references need it.
- A comparison with GAMS that starts from a named closure asks for `unit_sigma="gams"`.

The versions of the GAMS model of 2026 (NOFLEX and FLEX) already use 1 for government and
investment; only transport margins stay at 1.01 there.

## Issues

MAR-367.

## Impact (areas, ADRs)

`templates/gtap`. ADR 0012 holds: the field defaults do not change.

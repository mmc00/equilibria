# templates/gtapcour specification

Last synced: 2026-12-04

## Purpose

RunGTAP 3.75's GTAPCOUR (`data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab`,
GTAP 6.1 with a Cournot oligopoly, increasing returns and entry) as an
equilibria levels blocks template on gtap6's blocks, in parity with its
recorded GEMSIM runs (MAR-274), and the shared imperfect-competition blocks it
introduces.

## Scope

`src/equilibria/templates/gtapcour/` and `src/equilibria/blocks/competition/`
(see `specs/areas.toml`). Out: GTAP 6.2 (`templates/gtap6`), the GTAP 7
templates (`templates/gtap`), the JAX backend (`port-to-jax`), GTAPTP14
(`data/gtaptp14`, not ported).

## Requirements

None yet: the change `gtapcour-levels-template` adds them as its tasks land.

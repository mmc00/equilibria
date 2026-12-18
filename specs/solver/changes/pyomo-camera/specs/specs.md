## ADDED Requirements

### Requirement: The driver takes an optional camera
Source: MAR-218

`fly`, `fly_period` and `Exercise` must accept an optional camera and call it at
the start of each period, after its preparation, after its solve and at the end
of the run; without a camera the driver must behave exactly as before, and the
camera must not be active outside the run that received it.

- WHEN `Exercise(..., camera=c).run()` flies base, check and shock THEN `c` sees
  `start`, `prepared` and `solved` for each period, in order, then `final`.
- WHEN a run raises THEN no camera is active after it.

### Requirement: Pyomo photos can be retaken on the core
Source: MAR-218

`scripts/family/regen_photos.py` must rewrite any photo variant of
`family.photos.VARIANTS` from a run on the core driver, in the layout the family
tests read, with its `model_print.json` and `source.yaml`.

- WHEN the 3x3 photos are retaken on the data they were taken on THEN every A,
  B, P, S, final and settled value matches the frozen photos within 1e-9
  relative and B's pairing is equal; A2 is taken right before the solve, so it
  also holds what the last preparation steps write.

### Requirement: Any Pyomo template can have a prep snapshot
Source: MAR-218, maintainer decision of 2026-12-17

A Pyomo template must be able to record and check a prep snapshot: the hash of
every model component right before each solve and at the end of a run with a
fake solver; the check must name each component that changed and in which call.

- WHEN one coefficient of a `simple_open` block changes THEN its snapshot test
  fails naming that component.

## MODIFIED Requirements

## REMOVED Requirements

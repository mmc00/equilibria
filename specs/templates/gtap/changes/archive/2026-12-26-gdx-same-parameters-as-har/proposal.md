# GTAP v7: a base gives the same parameters from GDX as from HAR

## Why

The same base gave other parameters from GDX than from HAR. From GDX, land and natural
resources moved freely between activities, where GAMS moves land in part (`endws`) and keeps
natural resources fixed (`endwf`); `ESUBG`, `RORFLEX` and `ESUBS` were not read; `FTRV` and
`FBEP` were not read.

Measured against the GAMS MCP results, base solved and tariffs up 10 %, cells within 0.1 %
after the shock: 9x10, 100 % from both formats; 10x7, 100 % from HAR and 88.6 % from GDX. 9x10
cannot show it: one activity uses its land and one its natural resources.

## What changes

- The two loaders fill the elasticities and the flows with the same code: the GDX file gives
  its parameters under the names of the HAR headers.
- The kind of a factor comes from the sets of GAMS, in the file or in the file of sets next to
  it, and only without them from `ETRAE` and the name of the factor.
- A test asks for equal parameters from the two formats, on 9x10 and on 10x7 written as GDX.

Not here: the HAR loader does not change, and the names in lower case of `v7_consolidated.gdx`
are still not read.

## Issues

MAR-379.

## Impact (areas, ADRs)

`templates/gtap`. No ADR.

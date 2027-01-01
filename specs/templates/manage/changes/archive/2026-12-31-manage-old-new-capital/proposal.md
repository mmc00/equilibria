# Old and new capital in MANAGE

## Why

Every MANAGE base so far has one stock of capital that moves freely (putty-putty), so an activity
that loses its market shrinks at once. MANAGE-WB also has old and new capital (`vintages on`,
putty-clay), and the choice matters: in Ghana's baseline, 2030 oil output is 20 % higher with two
capitals and electronics 17 % lower.

## What changes

- A new reference, `data/manage/gha_gtap9_vintages`: GAMS with `vintages` and `updateOldVintage` on,
  the baseline and the VAT policy to 2030. The baseline ships in the package.
- `load` of such a run gives a model with a second production tree, for the new capital, and the
  market of the two (`ManageVintages`).
- Each year the old capital is last year's less depreciation, and the shares of its tree move, as GAMS
  updates them.
- `CESTree` takes shares that move from year to year (`share_shifter`).

## Issues

MAR-406.

## Impact (areas, ADRs)

`templates/manage`, `blocks/production`, `compare` (a map). ADR-0009, ADR-0010, ADR-0013.

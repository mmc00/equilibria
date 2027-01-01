# Delta: templates/manage

## ADDED Requirements

### Requirement: Capital can be old and new
Source: MAR-406, change manage-old-new-capital, `data/manage/gams/inc/model.inc` (`e_trentKaps` to
`e_xfacFpCap`), `inc/solve/iterloop.inc`

- WHEN the data come from a GAMS run with `vintages` on THEN last year's capital, less depreciation, stays
  in its activity, only the new capital moves, and an activity that shrinks leaves part of the old one
  idle at a lower rent.
- WHEN a year after the first is solved THEN the shares of the old tree are updated as GAMS does, so last
  year's new capital joins the old one.
- WHEN Ghana runs to 2030 THEN every cell matches `data/manage/gha_gtap9_vintages`, the baseline and the VAT
  policy, but `interest` in a year with almost no public borrowing, the foreign interest of 2029 and 2030 that
  reads it, and the new capital of `a-p_c` in 2020, within 3e-5: GAMS's own rows are loose there.
- WHEN the run has `updateOldVintage` off, `sectSpecInv` on, or an activity with no capital THEN it is an
  error that says so.
- WHEN the data have one capital THEN the model is the one it was.

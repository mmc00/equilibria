# Traps seen in the MANAGE port (stretch 1)

Each line is a real failure with its fix. Worked example: `src/equilibria/templates/manage/` and `tests/templates/manage/`.

## Blocks

- Reuse a shared block first (`equilibria.blocks`); read each named field's GAMS domain before using it
  (`shifter` on a node vs on a leaf edge). Do not edit a shared block inside a model PR beyond what the
  test of absence needs; an old test that asserted "not implemented" is replaced, not kept.
- `$` conditions become row instances through the share support or GAMS's own condition; guard both ways
  (extra and missing rows) against the dictionary.
- Existing primal Armington/CET need both sources positive; a dual form with one row per source is a
  different block (`ArmingtonDual`, `CETDual`).
- Declare variables on the cells that exist, not on GAMS's dense domain (50k-170k cells otherwise).

## Pyomo

- A constant on the left (`0 == body`) flips the residual sign: write `0 =e= x` rows as `-x == 0`.
- `v == w` of two bare variables is stored as `w - v`: write `v - w == 0`. Only a shaken point shows it.
- Pyomo evaluates both branches of `Expr_if`: keep both finite.
- An equation over two copies of one set (`transfers(inst, inst)`) lost its rows (the second index
  reused the first's values; MAR-265). Workaround: an alias set. Ticket it; do not edit `core/` in a model PR.
- `lb == ub` is not Pyomo `fixed`: `.fix()` cells held by bounds before `reflect`.

## Assembly

- A free cell no row reads is not a CONVERT column: fix it at its start. The squareness test (free cells
  read by rows == CONVERT columns) is the cross-group test that finds a group's leftover free shifters.
- The closure is a set of fixed cells, not a block; carry it as data per year.
- Start-point rules (`resLastYear`-style) are mostly four factors (copy, volume, value, price) with
  exceptions; an unknown family raises, a cell the file does not set starts at 0.
- Parameters with fewer year records than their siblings are dynamic-init gaps (`p_gammaFundF`): read
  them at the solve year before calling a residual a bug.

## Repo

- A new `ModelTemplate` trips the door check: plan a `PENDING` entry in `core/door.py` and the list in
  `tests/core/test_door_contract.py` in the template PR (ADR-0012).
- Test file basenames must be unique across `tests/` (CI collects them): prefix with the model.
- `plan_test_groups.py --refresh-files` drops files that skip locally: back up, refresh, restore, add your lines.
- `spec_tools.py check-pr` diffs `base...HEAD` only: commit first or it prints nothing and exits 0.
- A scratch script must never write into a recorded result folder (`test_data_tree` catches it).
- A new shock set needs its own dataset name: `reference()` treats missing variant keys as free.
- No `timeout` on macOS; fish and zsh do not word-split `$F`: pass file lists explicitly.

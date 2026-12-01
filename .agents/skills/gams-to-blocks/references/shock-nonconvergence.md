# A shock that does not converge in one solve

Worked example: `src/equilibria/templates/manage/shocks.py` (`stepped`, `sign_flips`,
`manage_shock_year`), `tests/templates/manage/test_manage_shocks.py`, `data/manage/gha_gtap9_shocks/`.
Spec: `specs/templates/manage/changes/archive/2026-11-30-manage-template/design.md`, section "Shocks".

## First: how GAMS applies the shock

Read the driver (MANAGE: `run.gms:120-157`) before writing a shock. A closure step after the shock file
(`fixTaxesLambda`) may overwrite a `.fx` on the rate itself: shock the shifter. A shock that fixes a cell
the baseline leaves free swaps the closure: the row for that cell drops (an `@overwrite` block, ADR-0004,
and a hold list). Cells the shock fixes that the baseline leaves free and unread are held, not released.
Shocks are data in the shock block (ADR-0003), not edits to a block.

## The order when IPOPT fails or lands elsewhere

1. Evaluate the reference's point in your rows (put its GDX levels into the model, list the worst rows).
   If it satisfies them, the model is right and the path is the problem. If not, it is a model bug.
2. Compare GAMS's row scaling. GAMS divides each row by a lagged level; IPOPT's line search follows the
   biggest rows. Check the reference with scaling off: if GAMS also fails, scaling is the cause.
   IPOPT with GAMS's row divisors as user scaling can reach the same root.
3. Try `equilibria.solver.newton_tr.newton_tr` on the unscaled square system (PyNumero F and J of the
   model). In MANAGE it reached GAMS's root in 1 step for the baseline and 4 shocks and in 2 for tariff_half.
   Keep references to the NLP between steps: rebuilding it per step crashed (rc 138).
4. Only then step (homotopy): the shocked fixed cells interpolated over n solves.
5. Choose n by a reference-free rule: the fewest steps with a converged solve and no quantity or price
   changing sign (`sign_flips`). Never "the n that matches GAMS": that tunes a knob on the test's answer.
6. Confirm n on the PR's Linux CI. IPOPT's path differs by platform (oil_price: 2 pass on macOS, 3 on
   Linux). If CI fails, raise n by the same rule and tell the owner.

Do not try `mu_strategy`, `bound_relax_factor`, `mu_init`, `tol` or `max_iter` by hand: in MANAGE none helped.

## Two roots

A system can have a second root GAMS's MCP does not exclude (MANAGE tariff_half in 2 steps: output -14,097,
163 cells changed sign). A large parity miss on one shock means: evaluate the reference's point in your rows
before hunting bugs. The economic check (no sign change, except balances GAMS's own run changes) separates
the roots without the reference.

## When one cell is loose in the reference

Measure conditioning, not only residuals: plug the GDX point into the rows, finite-difference the suspect
cell and divide by GAMS's row scale (MANAGE vat_up interest: d residual / d interest was -6.3e-3, so a
1e-8 residual is worth 7.6e-5). Re-recording at a tighter GAMS tolerance (ask the owner) needs proof that the
baseline does not move. Show the measurement and stop: the owner chooses an absolute floor, an exclusion or a tighter rerun. Do not add an xfail on your own; an xfail is an exclusion.

## The moves test

Per shock: the largest relative change from the baseline over free cells (family floor in the denominator),
in ours and in the reference. A no-op shock must fail it. State the measured values (MANAGE: ours equals
GAMS's to the digit for each shock).

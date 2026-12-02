# TABLO shapes: levels form, shared block, what to check

Most equations of a linearised TABLO are one of a few shapes. The shape names the levels
function; the index domain names the block. Worked example: the equation table in
`specs/templates/horridge_simple/changes/archive/2026-12-01-simple-levels-template/design.md`
("Equation by equation"), and `src/equilibria/templates/horridge_simple/blocks.py`.

Notation: lower case is the percent change of the upper-case level; `V` is a value
coefficient (Read or Formula, updated by an Update statement).

| Shape (linearised) | Levels form | Shared block | What to check |
|---|---|---|---|
| `ID01[V]*p = sum_s V_s*p_s` (value-weighted price) | The unit-cost (dual price) of the demand next to it: CES `(sum a p^(1-σ))^(1/(1-σ))`, Leontief `sum a p`, Cobb-Douglas `prod p^a` | `CESTree` dual-price row | σ of each parent in the data (0, 1, other); the parent's shares sum to 1 for σ = 1; the ID01 guard (a parent with no child has no row) |
| `x = xcomp - σ*(p - pcomp)` | CES demand `X = a Q (P/p)^σ`; σ = 0 is Leontief | `CESTree` demand row | the index domain: one composite per good, or per (good, user)? SIMPLE: per (good, user), so `CESTree` with every user as owner, not `ArmingtonDual` |
| `xcomp + pcomp = wtot` | Cobb-Douglas: constant value share, `P_c X_c = a W` | `CESTree` with σ(parent, owner) = 1 | the top's dual price is the CD price index; σ = 1 needs the Cobb-Douglas branch |
| `xcomp = z` | Leontief demand `X_c = a Z` | `CESTree` with σ = 0 | none beyond the shares |
| `x = z + a - σ*(p + a - pf)` (a technical-change term inside the CES) | Factor-augmenting shifter: effective price `p*A` | `CESTree` shifter λ, with `λ = 1/A` | the shifter's direction: `CESTree` divides the price by λ, the TABLO multiplies by A. A shock `a = -10` is λ = 1/0.9, not 0.9 or 1.1. Keep A as the instrument and a link row `λ*A = 1` |
| `VTOT*w = sum V_i*(p_i + x_i)` | A value total, exact: `W = sum P_i X_i` | model-specific (national accounts) | none: exact in levels |
| `sum_i V_i*(xbar - x_i) = 0` or `VTOT*x = sum V_i*x_i` (value-weighted quantity) | A Divisia index. A plain sum `sum X_i` is exact only if the weights' ratios cannot move (one price for every i) | none: a post-solve step if the weights move | read the Formula and Update behind `V`: if V is recomputed each step and the prices differ, there is no end-point form (Laspeyres, Paasche, Fisher all miss); compute it as a chained Tornqvist over K solves along the shock |
| `100*V*del = sum E(e - w) - M(m - w)` on a `(change)` variable | The ordinary change of a ratio: `B = (E - M)/Y`, `del = B(shock) - B(check)` | model-specific | the base level may be negative: set the lower bound to -inf, not the default floor |
| `p = pf + phi`, `z = xdem("dom")` (a link) | An identity row, `P = PF*PHI`, `Z = XDEM` | model-specific (often a set map such as SEC = COM ∩ IND) | the map is one-to-one; the numeraire is fixed by the closure, so no extra numeraire row |
| `x = f - η*(p - phi)` with a constant η in the equation | Constant-elasticity curve `X = X0*F*(P/PHI)^(-η)` | model-specific | η is hard-coded in the TABLO, not in the HAR: make it a named parameter with that default (SIMPLE: 5.0 export, 0.5 factor CES) |

## Before matching a block

- Read the equation's index sets first, the form second.
- The stdcge blocks of `simple_open` hard-code their set and variable names (I, J, F, Q, PQ);
  the name-parametrised ones are `CESTree`, `ArmingtonDual` and `AgentPrices`.
- A leaf price that does not depend on the owner still needs a (leaf, owner) price for
  `CESTree`: `AgentPrices` with a zero rate is the glue.
- A shared-block change for one model proves the other models' numbers do not move
  (`tests/blocks/test_ces_tree.py`, simple_open, MANAGE: about 5 minutes and 1.3 GB).

## Calibration

With base prices 1, every base quantity is its base value and every parameter is a value
share of the HAR (SIMPLE: about 60 lines). Take the shares from the cost side so the
unit-cost rows hold exactly; the float32 noise of large HAR files then sits in the market
rows and the `check` period absorbs it. Pick flattened set orders that match the HAR's
memory order. Read float32 HAR arrays as float64 at once.

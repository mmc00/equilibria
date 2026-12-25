## ADDED Requirements

### Requirement: Every balancing method has one parent and balances a SAM or a MIP
Source: ADR-0015, change one-parent-for-balancing-methods

RAS, GRAS, `SignedRAS`, `FilledRAS` and IPFP must be subclasses of `Balancer`, which has the
passes, the stopping rule and the result. `method.balance(table)` must accept a `Sam`, a `SAM`
or a `MIPData` and return a balanced copy with the name of the method, the iterations and the
gap before and after. It must not change `table`, and must raise a `ValueError` that names the
accounts when the result does not balance by more than 0.01 %.

- WHEN the table is a `MIPData` THEN `X`, `Z_m`, `F_m` and `VA` do not change.
- WHEN GRAS runs on the example of Temurshoev, Miller and Bouwmeester (2013) THEN it gives the
  published matrix.
- WHEN `ras_balance`, `gras_balance`, `balance_mip_*` or `ipfp_rebalance` converged before
  THEN they give the same numbers.

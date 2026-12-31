"""residual_region="auto": the model chooses the residual region.

It lives here, below the builders, so that EVERY entry point that receives a
residual region resolves it: build_block_model, build_block_single_period,
GTAPMultiPeriodModel, gtap_sparse/gtap_loglevels,
calibrate_base and build_sp_reference. An unresolved "auto" matches no region:
eq_walras would sum ALL of them and eq_yi would skip none, a wrong model with no
error.
"""

from __future__ import annotations

from typing import Any

AUTO = "auto"


def resolve_residual_region(
    params: Any, sets: Any, closure: Any, residual_region: str
) -> str:
    """Return the residual region, choosing it when ``residual_region == "auto"``.

    "auto" picks the region with the largest base investment. With walras free, the
    Newton step at the start of the shock loads the Walras imbalance onto yi[rres]
    (eq_yi is skipped there and eq_walras sums only rres). On gtap7_20x41 the usual
    residual, ROW, is tiny (yi=0.086): the step asks it for +4.37, ROW goes negative
    and PATH stalls; with "auto" (CHN, the largest) the shock converges in 0.5 min.

    Only under capFix and capShrFix. Under capFix savf = pigbl·savf_bar outside rres
    and the savf_bar sum to zero, so rres lands on pigbl·savf_bar[rres] too; under
    capShrFix the shares of world net investment sum to one, so rres keeps its own.
    The equilibrium does not depend on the choice
    (tests/templates/gtap/test_residual_region_auto.py checks both cell by cell). Other
    closures make rres absorb a different quantity.
    """
    if residual_region != AUTO:
        return residual_region
    savf_flag = str(getattr(closure, "savf_flag", "capFix"))
    if savf_flag not in ("capFix", "capShrFix"):
        raise ValueError(
            'residual_region="auto" is only valid under capFix and capShrFix '
            f"(got {savf_flag}): elsewhere the residual region changes the equilibrium; "
            "declare it."
        )
    yi = {str(r): params.benchmark.base_investment(r, sets.i) for r in sets.r}
    return max(yi, key=lambda r: yi[r])

"""What a user reads when a GTAP shock does not solve on JAX (MAR-370)."""

from __future__ import annotations

import warnings

import pytest

pytest.importorskip("jax")

from equilibria.doctor import check_run  # noqa: E402
from equilibria.family.why_stalled import Stuck  # noqa: E402
from equilibria.gtap import (  # noqa: E402
    GTAP,
    ClosureConfig,
    Exercise,
    gtap_static,
    load,
    results,
    shock,
)


@pytest.mark.parametrize("savf_flag", ["capFlex", "capFix"])
def test_an_unsolved_shock_says_where_and_what_to_try(savf_flag, monkeypatch, tmp_path):
    """Newton gets three iterations, so the shock fails; where it is stuck is fixed here
    to a whole country, to read the advice of each closure."""
    monkeypatch.setenv("EQUILIBRIA_FAMILY_CACHE", str(tmp_path))
    monkeypatch.setenv("EQUILIBRIA_GTAP_SCIPY_MAXITER", "3")
    from equilibria.solver import newton_gtap

    real, seen = newton_gtap._where, []

    def where(*a):
        seen.append(real(*a))
        return Stuck("economy", ("USA",), row=seen[-1].row, off=seen[-1].off)

    monkeypatch.setattr(newton_gtap, "_where", where)
    p = load("nus333")
    cfg = ClosureConfig.gtap_default(savf_flag=savf_flag)
    cells = {(i, d): 60.0 for i in p.sets.i for d in p.sets.r}
    ex = Exercise(
        GTAP(p, cfg, residual_region=list(p.sets.r)[-1], backend="family"),
        gtap_static("gtap", solve_check=False),
        shock=shock({"tm": cells}, p, cfg),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        codes = ex.run()
    why = codes["shock"]["why"]
    assert codes["shock"]["code"] == "code 2" and len(seen) >= 2
    assert all(s.row.startswith("eq_") and s.off > 0 for s in seen)
    assert "stuck on the whole economy of USA" in why
    assert ("savf_flag='capFix'" in why) is (savf_flag == "capFlex")
    assert any(why in str(w.message) for w in caught)
    assert [c.fix for c in check_run(ex) if c.name == "shock: solver"] == [why]
    with pytest.raises(RuntimeError, match="stuck on the whole economy of USA"):
        results(ex)

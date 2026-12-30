"""The base equations of the blocks model against GAMS's, from the single-period build.

``test_gtap7_nl_parity`` checks the base, the check and the shock of the model the
driver solves. This one builds the base with ``build_block_single_period``, which that
path does not use, so an error in the single-period composition alone shows here.
Nothing is solved: it needs no solver and no GDX.

A .nl row has two parts: the linear coefficients and the nonlinear segment (CES powers,
elasticities). ``diff_nl_models`` compares the first. It therefore sees different linear
coefficients, rows and columns that appear or go, different bounds and whole families
missing on one side, and it does not see:
  - a change inside a nonlinear term. Measured (2026-09-21): ``1.0001 * and_val * xp``
    in eq_nd leaves the gate green, because the factor goes to the nonlinear segment
    (eq_nd writes only two linear columns: nd and xp);
  - anything of an equation GAMS does not have (eq_pp_rai).
The gates that solve and compare levels (mcp, nlp) cover the nonlinear part.

Run:
    uv run pytest tests/templates/gtap/test_blocks_nl_parity.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from equilibria.sources import dataset_dir, find_reference

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT / "scripts/gtap"))

from coverage_matrix import nl_rows  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gtap7_nl_parity import _KNOWN_GAPS, gap_counts  # noqa: E402

# The same list as test_gtap7_nl_parity: the coverage matrix is the only source.
DATASETS = [
    r.dataset
    for r in nl_rows()
    if r.ci_status == "ci" and r.dataset.startswith("gtap7_")
]


@pytest.mark.parametrize("dataset", DATASETS)
def test_blocks_nl_parity_base(dataset: str, tmp_path: Path) -> None:
    """The coefficients of the blocks .nl match the GAMS fixture (base)."""
    from _nl_parser import parse_nl
    from nl_compare import diff_bounds, diff_nl_models

    from equilibria.templates.gtap.gtap_block_model import build_block_single_period
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
    from equilibria.templates.gtap.gtap_parameters import GTAPParameters
    from equilibria.templates.gtap.gtap_solver import GTAPSolver

    # Python is built with ifSUB=0, so the GAMS .nl recorded with ifSUB=0 (#23)
    fixture_dir = find_reference(
        dataset, "gams", form="nl", mode="altertax", ifsub=0, fbep="zero"
    )
    if fixture_dir is None:
        pytest.skip(f"no recorded GAMS .nl for {dataset}")
    gams_nl_path = fixture_dir / "gams_base.nl"
    har_dir = dataset_dir(dataset)
    if not (har_dir / "basedata.har").exists():
        pytest.skip(f"no HAR data for {dataset}")

    closure_config = GTAPClosureConfig(if_sub=False)

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=har_dir / "basedata.har",
        sets_path=har_dir / "sets.har",
        default_path=har_dir / "default.prm",
        baserate_path=har_dir / "baserate.har",
    )

    residual_region = list(p.sets.r)[-1]
    m = build_block_single_period(
        p, p.sets, closure=closure_config, residual_region=residual_region
    )

    # The closure and the squareness patches of a solve, so that the comparison
    # measures the form of the model and not a closure difference.
    solver_helper = GTAPSolver(m, closure=closure_config, solver_name="path", params=p)
    solver_helper.apply_closure(closure_config)
    solver_helper.apply_conditional_fixing()

    from _closure_patches import apply_squareness_patches

    apply_squareness_patches(m, p, label="blocks-nl-write-base")
    solver_helper.apply_aggressive_fixing_for_mcp()

    out_path = tmp_path / "blocks_base.nl"
    m.write(str(out_path), format="nl", io_options={"symbolic_solver_labels": True})

    tol_rel = 1e-4
    py_nl = parse_nl(out_path)
    gams_nl = parse_nl(gams_nl_path)

    result = diff_nl_models(py_nl, gams_nl, tol_rel=tol_rel, py_period="base")
    b_diffs, _, _ = diff_bounds(py_nl, gams_nl, tol_rel=tol_rel)

    # Without the .col/.row files next to the GAMS .nl there are no names to pair, the
    # diff is empty and the test would pass having compared nothing.
    assert result["n_common_cons"] > 0, (
        f"[{dataset}/base] no named row in common with {gams_nl_path}: "
        "are its .col/.row files missing?"
    )

    # The gaps pinned in test_gtap7_nl_parity (#188).
    assert gap_counts(result["family_stats"]) == _KNOWN_GAPS.get(dataset, {}), (
        f"[{dataset}/base] coefficient diffs vs GAMS fixture differ from the "
        f"pinned known gaps {_KNOWN_GAPS.get(dataset, {})}:\n"
        + "\n".join(
            f"  {fam}: {st['n_diff']} diffs (max_rel={st['max_rel']:.2e})"
            for fam, st in result["family_stats"].items()
            if fam in gap_counts(result["family_stats"])
        )
    )
    assert len(b_diffs) == 0, (
        f"[{dataset}/base] {len(b_diffs)} variables con bounds distintos"
    )

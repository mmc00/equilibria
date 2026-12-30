"""GTAP7 .nl structural parity gate.

For each gtap7_* dataset of the coverage matrix's .nl rows, writes the .nl of the
case the MCP gate builds (the blocks model on the core driver, altertax, ifSUB=0)
and compares its coefficients family by family with the GAMS .nl recorded under
data/, in the base, check and shock.

Nothing is solved: each period is written at its calibrated starting point, so the
gate needs neither PATH nor GAMS (``nl_compare.build_python_nls_unsolved``). A
change in an equation, in how a parameter loads or in a set shows up here at once.
gtap7_20x41 has no recorded .nl (too large for git).

Run:
    uv run pytest tests/templates/gtap/test_gtap7_nl_parity.py -v
    uv run pytest tests/templates/gtap/test_gtap7_nl_parity.py -v -k gtap7_10x7

Scope (measured). An .nl keeps each row in two parts: the LINEAR Jacobian
coefficients and the NONLINEAR segment (CES powers, elasticities).
``diff_nl_models`` compares the first. So this gate sees different linear
coefficients, rows or columns that appear or disappear and different bounds, and it
does NOT see:
  - a change INSIDE a nonlinear term. Measured (2026-09-21): turning
    ``and_val * m.xp[r,a]`` into ``1.0001 * and_val * ...`` in eq_nd leaves it green;
  - an equation GAMS does not have (eq_pp_rai), with no row to pair it to.
The gates that solve and compare levels (mcp, nlp) cover the nonlinear core.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from equilibria.sources import iter_sources, load_source, reference

ROOT = Path(__file__).resolve().parents[3]

# The gate builds Python with ifSUB=0 and the data's FBEP sign, so it reads the GAMS
# .nl recorded with both (#23: the old fixtures were ifSUB=1).
NL_VARIANT = {"form": "nl", "mode": "altertax", "ifsub": 0, "fbep": "header"}

sys.path.insert(0, str(ROOT / "scripts/gtap"))

from coverage_matrix import nl_rows  # noqa: E402


def nl_datasets() -> list[str]:
    """Datasets with a recorded GAMS .nl in NL_VARIANT (data/, ADR-0010).

    Does not feed DATASETS: the CI list comes from the coverage matrix
    (nl_rows()); this one documents what is on disk.
    """
    return sorted(
        {
            r.dataset
            for r in iter_sources()
            if r.kind == "result"
            and r.tool == "gams"
            and r.dataset
            and all(r.variant.get(k) == v for k, v in NL_VARIANT.items())
        }
    )


def test_nl_gate_asks_ifsub0() -> None:
    assert nl_datasets(), "no GAMS .nl recorded in data/"
    for ds in nl_datasets():
        folder = reference(ds, "gams", **NL_VARIANT)
        assert load_source(folder).variant["ifsub"] == 0


# Datasets whose .nl gate runs in CI, per the coverage matrix.
# Restricted to gtap7_* names: nus333/9x10 are kind="gtap" ci_status="ci"
# but their parity is covered by dedicated tests, not this .nl fixture gate.
DATASETS = [
    r.dataset
    for r in nl_rows()
    if r.ci_status == "ci" and r.dataset.startswith("gtap7_")
]


# Families where Python and GAMS write the SAME equation differently (eq_pf, eq_pft):
# the list and its measurement live in nl_compare, which the cascade uses too.
from nl_compare import WRITTEN_FORM_EQUIVALENT as _WRITTEN_FORM_EQUIVALENT  # noqa: E402

# Known gaps, pinned EXACTLY: {dataset: {family: n_diff}}, the same in every phase.
# The gate fails if a family appears, disappears or changes its count, so fixing one
# of them fails it too: delete its entry then.
#
# eq_pwmg / eq_xmgm (#188): Python's amgm shares sum to 1, as GEMPACK's; GAMS's keep
#   the data's rounding (nl_compare.NOT_GAMS_COEFFICIENTS). One diff per route where
#   the two differ by more than 1e-4.
_KNOWN_GAPS: dict[str, dict[str, int]] = {
    "gtap7_10x7": {"eq_pwmg": 4, "eq_xmgm": 4},
    "gtap7_15x10": {"eq_pwmg": 4, "eq_xmgm": 4},
}

# Rows the altertax build rebuilds in check and shock and the welfare rows a solve
# mutes: they must be compared in every phase, not drop out of the diff in silence.
_ALWAYS_COMPARED = {"eq_nd", "eq_va", "eq_u", "eq_ug", "eq_us", "eq_pm"}


def gap_counts(family_stats: dict) -> dict[str, int]:
    """{family: n_diff} the gate checks against _KNOWN_GAPS."""
    return {
        fam: st["n_diff"]
        for fam, st in family_stats.items()
        if st.get("n_diff", 0) > 0
        and not st.get("_structural_fp")
        and fam not in _WRITTEN_FORM_EQUIVALENT
    }


@pytest.mark.parametrize("dataset", DATASETS)
def test_gtap7_nl_parity(dataset: str, tmp_path: Path) -> None:
    """The .nl coefficients match GAMS in every phase data/ has a GAMS .nl for."""
    from _nl_parser import parse_nl
    from nl_compare import build_python_nls_unsolved, diff_bounds, diff_nl_models

    fixture_dir = reference(dataset, "gams", **NL_VARIANT)
    phases = [
        p for p in ("base", "check", "shock") if (fixture_dir / f"gams_{p}.nl").exists()
    ]
    assert {"base", "shock"} <= set(phases), f"{fixture_dir} lacks a phase: {phases}"

    paths = build_python_nls_unsolved(dataset, phases, tmp_path)
    assert set(paths) == set(phases)

    tol_rel = 1e-4
    for phase in phases:
        py_nl = parse_nl(paths[phase])
        gams_nl = parse_nl(fixture_dir / f"gams_{phase}.nl")

        result = diff_nl_models(py_nl, gams_nl, tol_rel=tol_rel, py_period=phase)
        b_diffs, _, _ = diff_bounds(py_nl, gams_nl, tol_rel=tol_rel)

        # Rows are paired BY NAME, and the names live in the .col/.row sidecars: with
        # those missing nothing pairs up and "0 diffs" would mean nothing compared.
        missing = _ALWAYS_COMPARED - set(result["family_stats"])
        assert result["n_common_cons"] > 0 and not missing, (
            f"[{dataset}/{phase}] {result['n_common_cons']} rows in common with GAMS; "
            f"families not compared: {sorted(missing)}. Are the .col/.row sidecars of "
            f"{fixture_dir / f'gams_{phase}.nl'} there?"
        )

        gaps = gap_counts(result["family_stats"])
        assert gaps == _KNOWN_GAPS.get(dataset, {}), (
            f"[{dataset}/{phase}] coefficient diffs against GAMS differ from the "
            f"pinned known gaps {_KNOWN_GAPS.get(dataset, {})}:\n"
            + "\n".join(
                f"  {fam}: {st['n_diff']} diffs (max_rel={st['max_rel']:.2e})"
                for fam, st in result["family_stats"].items()
                if fam in gaps
            )
        )
        assert len(b_diffs) == 0, (
            f"[{dataset}/{phase}] {len(b_diffs)} variables with different bounds"
        )


def test_the_gate_sees_a_missing_tariff(tmp_path: Path) -> None:
    """The check has no tariff and the shock has the 10 % one: the check's .nl against
    GAMS's shock must differ in the row that carries the tariff, and only there."""
    from _nl_parser import parse_nl
    from nl_compare import build_python_nls_unsolved, diff_nl_models

    folder = reference("gtap7_3x3", "gams", **NL_VARIANT)
    nl = build_python_nls_unsolved("gtap7_3x3", ["check"], tmp_path)["check"]
    for names in (nl.with_suffix(".row"), nl.with_suffix(".col")):
        names.write_text(names.read_text().replace("check]", "shock]"))
    result = diff_nl_models(
        parse_nl(nl), parse_nl(folder / "gams_shock.nl"), py_period="shock"
    )
    gaps = gap_counts(result["family_stats"])
    assert set(gaps) == {"eq_pm"}, gaps

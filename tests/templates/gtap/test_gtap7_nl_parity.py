"""GTAP7 .nl structural parity gate.

For each gtap7_* dataset of the coverage matrix's .nl rows, regenerates the Python .nl and
compares its coefficients family-by-family against the GAMS reference .nl
fixture (generated once via NEOS and committed to the repo).

This test does NOT solve the model — it only builds the Pyomo NL and diffs
its coefficients. A change in any equation, parameter loading, or set
structure will surface here immediately.

Datasets covered (in git):
  gtap7_3x3, gtap7_3x4, gtap7_5x5, gtap7_10x7, gtap7_15x10

Large datasets (gtap7_20x41) are excluded from CI because the GAMS fixture
is too large for git; run manually with --dataset gtap7_20x41.

Run:
    uv run pytest tests/templates/gtap/test_gtap7_nl_parity.py -v
    uv run pytest tests/templates/gtap/test_gtap7_nl_parity.py -v -k gtap7_10x7

ALCANCE (medido, no supuesto).  Un .nl guarda cada fila en dos partes: los
coeficientes LINEALES del Jacobiano y el segmento NO LINEAL (potencias CES,
elasticidades).  ``diff_nl_models`` compara la primera.  Por tanto este gate
detecta:
  - coeficientes lineales distintos, filas/columnas que aparecen o desaparecen,
    bounds distintos, y familias enteras ausentes en un lado.
y NO detecta:
  - un cambio DENTRO de un termino no lineal.  MEDIDO (2026-09-21): alterar
    ``and_val * m.xp[r,a]`` a ``1.0001 * and_val * ...`` en eq_nd deja el gate
    en VERDE, porque ese factor se absorbe en el segmento no lineal (eq_nd emite
    solo 2 columnas lineales: nd y xp).
  - nada de una ecuacion que no exista en GAMS (p.ej. eq_pp_rai: 0 ocurrencias
    en el comp .gms), porque no hay contraparte con la que emparejar.
Para el nucleo no lineal el gate que manda es el de solve+niveles (mcp/nlp).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from equilibria.sources import dataset_dir, iter_sources, load_source, reference

ROOT = Path(__file__).resolve().parents[3]

# The gate builds Python with ifSUB=0 (GTAPClosureConfig(if_sub=False)), so it
# reads the GAMS .nl recorded with ifSUB=0 (#23: the old fixtures were ifSUB=1).
NL_VARIANT = {"form": "nl", "mode": "altertax", "ifsub": 0, "fbep": "zero"}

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


# Familias donde Python y GAMS escriben la MISMA ecuacion de forma distinta (eq_pf,
# eq_pft): la lista y su medicion viven en nl_compare, que la cascada tambien usa.
from nl_compare import WRITTEN_FORM_EQUIVALENT as _WRITTEN_FORM_EQUIVALENT  # noqa: E402

# Real model gaps, pinned EXACTLY: {dataset: {family: n_diff}}, the same in
# every phase.  The gate fails if a family appears, disappears or changes its
# count, so fixing one of them fails it too: delete its entry then.  It was
# hidden while the gate compared against ifSUB=1 references (#23).
#
# eq_pwmg / eq_xmgm — #188.  amgm = VTWR/sum(VTWR) in Python, VTWR/(VCIF-VFOB)
#   in GAMS.  One diff per route where the two differ by more than 1e-4.
#
# eq_pfa (#187): one diff per subsidised factor cell whose gap, 2|FBEP|/EVFB,
# passes the compare's 1e-4 (tiny subsidies stay under it: gtap7_10x7's SSA Rice
# UnSkLab/SkLab/Capital, 2.8e-6 to 2.2e-5), while Python booked the subsidy as
# -FBEP/EVFB against the .nl reference's official net wedge EVFP/EVFB.
# The blocks (test_blocks_nl_parity) close it: their default "gams" basis is that
# net wedge (#191, #193).  The deprecated monolith this gate builds through
# nl_compare keeps the old sign (R-MONOLITH retires it), so the gap stays here.
_KNOWN_GAPS: dict[str, dict[str, int]] = {
    "gtap7_10x7": {"eq_pwmg": 4, "eq_xmgm": 4},
    "gtap7_15x10": {"eq_pwmg": 15, "eq_xmgm": 15},
}
_MONOLITH_EQ_PFA = {
    "gtap7_3x3": 12,
    "gtap7_3x4": 12,
    "gtap7_5x5": 20,
    "gtap7_10x7": 69,
    "gtap7_15x10": 177,
}


def _monolith_gaps(dataset: str) -> dict[str, int]:
    """The gaps this gate pins: the blocks' plus the monolith's eq_pfa."""
    gaps = dict(_KNOWN_GAPS.get(dataset, {}))
    if dataset in _MONOLITH_EQ_PFA:
        gaps["eq_pfa"] = _MONOLITH_EQ_PFA[dataset]
    return gaps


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
    """Python .nl coefficients match GAMS fixture for base/check/shock phases.

    The "check" phase (multi-period altertax CD step) is only diffed when a
    gams_check.nl fixture is present for the dataset.
    """
    from _nl_parser import parse_nl
    from _parity_datasets import DATASETS as DS_REGISTRY
    from nl_compare import build_python_nls, diff_bounds, diff_nl_models

    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    ds = DS_REGISTRY.get(dataset)
    if ds is None:
        pytest.skip(f"Dataset {dataset!r} not in registry")

    fixture_dir = reference(dataset, "gams", **NL_VARIANT)
    har_dir = dataset_dir(dataset)
    closure_config = GTAPClosureConfig(if_sub=False)

    # The "check" phase (multi-period altertax CD step) is opt-in per dataset:
    # it is compared only when a gams_check.nl fixture exists, so datasets that
    # only carry base/shock fixtures keep passing unchanged.
    phases = ["base", "shock"]
    if (fixture_dir / "gams_check.nl").exists():
        phases.insert(1, "check")

    build_python_nls(
        phases=phases,
        out_dir=tmp_path,
        closure_config=closure_config,
        har_dir=har_dir,
    )

    tol_rel = 1e-4
    for phase in phases:
        py_nl = parse_nl(tmp_path / f"python_{phase}.nl")
        gams_nl = parse_nl(fixture_dir / f"gams_{phase}.nl")

        result = diff_nl_models(py_nl, gams_nl, tol_rel=tol_rel, py_period=phase)
        b_diffs, _, _ = diff_bounds(py_nl, gams_nl, tol_rel=tol_rel)

        # ANTI-VACUIDAD.  La comparacion empareja filas POR NOMBRE, y los nombres
        # de un .nl viven en los sidecars .col/.row, no dentro del archivo.  Si la
        # fixture GAMS no los trae, ambos mapas salen vacios, `failures` queda
        # vacia y el assert de abajo pasa SIN HABER COMPARADO NADA — verde
        # fantasma.  nl_compare.py:2247 ya trata este caso como error en la
        # herramienta de diagnostico; el gate tiene que hacer lo mismo.
        assert result["n_common_cons"] > 0, (
            f"[{dataset}/{phase}] COMPARACION VACUA: 0 filas con nombre en comun "
            f"entre el .nl de Python y la fixture GAMS. Casi siempre es que a "
            f"{fixture_dir / f'gams_{phase}.nl'} le faltan los sidecars .col/.row, "
            f"asi que sus filas se parsean anonimas. Un '0 diffs' aqui no "
            f"significa 'la algebra cuadra'; significa que no se comparo nada."
        )

        assert gap_counts(result["family_stats"]) == _monolith_gaps(dataset), (
            f"[{dataset}/{phase}] Coefficient diffs vs GAMS fixture differ from "
            f"the pinned known gaps {_monolith_gaps(dataset)}:\n"
            + "\n".join(
                f"  {fam}: {st['n_diff']} diffs (max_rel={st['max_rel']:.2e})"
                for fam, st in result["family_stats"].items()
                if fam in gap_counts(result["family_stats"])
            )
        )
        assert len(b_diffs) == 0, (
            f"[{dataset}/{phase}] {len(b_diffs)} variables with different bounds"
        )

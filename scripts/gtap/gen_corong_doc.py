"""Generate docs/site/guide/gtap7_corong_correspondence.md from gtap7_corong.yaml.

Run:  uv run python scripts/gtap/gen_corong_doc.py
The output is a committed golden file; tests/compare/test_gtap7_corong.py enforces that
the committed file equals render() (CI fails on drift).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
YAML_PATH = ROOT / "src/equilibria/compare/maps/gtap7_corong.yaml"
DOC_PATH = ROOT / "docs/site/guide/gtap7_corong_correspondence.md"

_BANNER = (
    "<!-- GENERATED FROM src/equilibria/compare/maps/gtap7_corong.yaml: do not edit by "
    "hand.\n     Regenerate: uv run python scripts/gtap/gen_corong_doc.py -->"
)

# Blocks of the .tab, each starting at its first TABLO equation.
_BLOCKS = [
    ("E_qint", "Production"),
    ("E_fincome", "Regional income and household"),
    ("E_qpa", "Private consumption"),
    ("E_qga", "Government consumption"),
    ("E_qia", "Investment demand"),
    ("E_qms", "International trade and margins"),
    ("E_qds", "Domestic markets and agent prices"),
    ("E_pe1", "Factor markets"),
    ("E_ke", "Investment allocation and capital"),
    ("E_del_taxrout", "Tax revenue"),
    ("E_pfactor", "Numéraire and Walras' law"),
    ("E_pfactreal", "Reporting"),
    ("E_ugev", "Equivalent variation"),
    ("E_EV_ALT", "Welfare decomposition"),
]

_STATUS = [
    ("levels", "same content, written in levels"),
    (
        "index",
        "a Divisia index of the `.tab` written in levels as a Fisher, Törnqvist or "
        "unit-value index; equal to second order",
    ),
    ("inline", "substituted into another equation"),
    ("instrument", "sums exogenous shifters; equilibria exposes the instrument"),
    ("post_solve", "computed after the solve"),
    ("deviation", "different on purpose, or a branch is missing"),
    ("absent", "reporting or closure variable equilibria does not compute"),
]

_INTRO = """\
# GTAP 7: Corong, TABLO, GAMS and equilibria

{banner}

One row per equation of the GTAP v7.0 TABLO file (`gtapv7.tab` as shipped with RunGTAP
3.75), linked to the equation number in Corong et al. (2017), the GAMS equation of van
der Mensbrugghe (2018) and the equilibria equation family. Each row was read in both
definitions, the TABLO equation and the equilibria block, and the pairing is by
content, not by variable name. Where an equilibria equation differs on purpose, the
row says why.

Sources:

- Corong, E. L., Hertel, T. W., McDougall, R., Tsigas, M. E. and van der Mensbrugghe, D.
  (2017). The Standard GTAP Model, Version 7. *Journal of Global Economic Analysis*
  2(1): 1-119. DOI 10.21642/JGEA.020101AF.
- van der Mensbrugghe, D. (2018). The Standard GTAP Model in GAMS, Version 7.
  *Journal of Global Economic Analysis* 3(1): 1-83, Appendix A, Table A.1.

The table lives in `src/equilibria/compare/maps/gtap7_corong.yaml`;
`tests/compare/test_gtap7_corong.py` checks that it has one row per TABLO equation and
that every GAMS/equilibria pair is a pair of the tested name map (`gtap7_names.yaml`).

| Status | Meaning | Rows |
|---|---|---|
{status_rows}

**Unit elasticities.** {unit}
"""


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(f"`{v}`" if isinstance(v, str) else str(v) for v in value)
    return f"`{value}`" if isinstance(value, str) else str(value)


def _why(text: str | None) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def render() -> str:
    doc = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    rows = doc["equations"]
    counts = Counter(r["status"] for r in rows)
    out = [
        _INTRO.format(
            banner=_BANNER,
            status_rows="\n".join(
                f"| `{s}` | {m} | {counts.get(s, 0)} |" for s, m in _STATUS
            ),
            unit=doc["notes"]["unit_sigma"],
        )
    ]

    out.append("## Corrections to the published concordances\n")
    out.append(
        "Table A.1 of van der Mensbrugghe (2018) pairs GAMS and TABLO equations by the "
        "name of the variable they determine. Where the content of the TABLO equation is "
        "another GAMS equation, the table follows the content:\n"
    )
    out.append("| TABLO | Table A.1 | By content | Why |\n|---|---|---|---|")
    for r in rows:
        if r.get("table_a1"):
            out.append(
                f"| `{r['tablo']}` | {_cell(r['table_a1'])} | {_cell(r.get('gams'))} | "
                f"{_why(r.get('note'))} |"
            )
    out.append(
        "\nTwo slips in the prose of Corong et al. (2017) are resolved by the paper's own "
        "listings: `E_pe1` is equation 68 and `E_pe2` equation 71 (the text swaps them), "
        "and `E_qinv` implements equations 80 and 83 (the text says 78 and 83).\n"
    )

    out.append("## Deviations and index numbers\n")
    out.append("| TABLO | Corong | equilibria | Status | Why |\n|---|---|---|---|---|")
    for r in rows:
        if r["status"] in ("deviation", "index"):
            out.append(
                f"| `{r['tablo']}` | {_cell(r.get('corong_eq'))} | "
                f"{_cell(r.get('equilibria'))} | {r['status']} | {_why(r.get('why'))} |"
            )
    out.append("")

    starts = dict(_BLOCKS)
    out.append("## Full table\n")
    for r in rows:
        if r["tablo"] in starts:
            out.append(f"\n### {starts[r['tablo']]}\n")
            out.append(
                "| Corong | TABLO | GAMS | equilibria | Status | Why |\n"
                "|---|---|---|---|---|---|"
            )
        out.append(
            f"| {_cell(r.get('corong_eq'))} | `{r['tablo']}` | {_cell(r.get('gams'))} | "
            f"{_cell(r.get('equilibria'))} | {r['status']} | {_why(r.get('why'))} |"
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    DOC_PATH.write_text(render(), encoding="utf-8")
    print(f"wrote {DOC_PATH.relative_to(ROOT)}")

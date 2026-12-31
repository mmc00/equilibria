"""Bienestar de GAMS en los ejercicios de Burfisher: el fixture del test de bienestar.

Lee, con ``gdxdump`` (``_diff_core.gams_levels``), los niveles de ``ev``, ``cv``, ``u``,
``ug``, ``us`` y ``uh`` de cada ``<EXP>_capFlex.gdx`` que escribe
``gen_burfisher_gams.py`` y los guarda en
``data/gtap7/nus333/gams_burfisher_levels/welfare.json.gz``, con el formato de los otros
fixtures de niveles GAMS (``{exp: {var: [[clave, nivel], ...]}}``).

En GAMS estas variables son parte del MCP (``model.gms``: ``eveq``, ``cveq``, ``ueq``,
``ugeq``, ``useq``, ``uheq`` en ``model gtap``): el oraculo es lo que resolvio GAMS.

Uso (con GAMS en el PATH o ``GDXDUMP``)::

    PYTHONPATH=src:. python scripts/gtap/gams_welfare_fixture.py <dir de GDX>

With ``--shares`` it reads the ``<EXP>_capShrFix.gdx`` of ``gen_burfisher_gams.py
--savf-flag capShrFix`` instead, and keeps the ``SHARES_VARS`` levels in
``fixed_shares.json.gz`` (test_fixed_investment_shares).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "gtap")]

from _diff_core import gams_levels  # noqa: E402

VARS = ("ev", "cv", "u", "ug", "us", "uh")
SHARES_VARS = (
    "chiInv", "ev", "cv", "savf", "xigbl", "pigbl", "rorg", "rore", "rorc", "arent",
    "kapEnd", "yi", "regY", "gdpmp", "factY", "xs", "ps", "xet", "pet", "xw", "pe",
    "pmcif", "xmt", "pmt", "xf", "pf", "pft", "va", "nd",
)  # fmt: skip
FOLDER = ROOT / "data" / "gtap7" / "nus333" / "gams_burfisher_levels"


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("gams_dir", type=Path)
    ap.add_argument("--shares", action="store_true", help="the capShrFix runs")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    savf, names, file = (
        ("capShrFix", SHARES_VARS, "fixed_shares.json.gz")
        if a.shares
        else ("capFlex", VARS, "welfare.json.gz")
    )
    out = a.out or FOLDER / file

    data: dict[str, dict[str, list]] = {}
    for gdx in sorted(a.gams_dir.glob(f"*_{savf}.gdx")):
        exp = gdx.name.removesuffix(f"_{savf}.gdx")
        data[exp] = {
            v: [[list(k), x] for k, x in sorted(gams_levels(gdx, v).items())]
            for v in names
        }
        if not all(data[exp].values()):
            print(f"{exp}: falta alguna variable en el GDX", file=sys.stderr)
            return 1
    out.write_bytes(gzip.compress(json.dumps(data, sort_keys=True).encode(), mtime=0))
    print(f"{len(data)} ejercicios -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

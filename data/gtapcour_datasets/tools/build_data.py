"""Build GTAPCOUR datasets from public RunGTAP data (MAR-290).

RunGTAP 3.75 has one GTAPCOUR dataset, IRTSPROF's 28x3 (Morocco, EU, ROW). Two
more come from versions of the same package that run the standard GTAP 6 model
on the same header layout:

- ``gtapcour_3x3`` from BOOK3X3 (Hertel's book, Chapter 2: USA, EU, ROW; food,
  mnfcs, svces);
- ``gtapcour_10x10`` from TP07 (GTAP Technical Paper 7, Francois, McDonald and
  Nordstrom: 10 regions, 10 commodities; CHN plays MOR, E_U plays EU).

Not ASA7X5 (the GTAP course's South Africa 7x5), nor any version built on its
data (ACORS3X3, ASADEFTA, CORRSENS...): its saving is 1.9e-5 over net
investment and its margins 5e-6 over their supply. GEMPACK starts from the data
as they are; a levels model must balance them in its check, which moves values
by about 1e-5 (2026-12-11). BOOK3X3, TP07 and the 28x3 are within 4e-7.

gtapcour.tab reads three headers those versions lack. They are added here, and
nothing else changes except ESBD (maintainer, 2026-12-11):

- ``OLIG`` (default.prm): 1 on the oligopoly sectors, 0 elsewhere;
- ``CVR`` and ``SCAL`` (basedata.har, over OLIG_COMM x REG): copied from the
  28x3 cell of an analogue sector and region (``ANALOGUE``), so they have the
  28x3's shape (high in the home region, low in the rest of the world). They are
  test values, not estimates;
- ``ESBD`` := ``ESBM`` on every sector, as IRTSPROF's default.prm has it: the
  Cournot equations assume a non-nested Armington (gtapcour.tab).

Every other header is written back with the same values (checked on read-back),
but the creation headers (XX*), which are dropped; sets.har and baserate.har are
copied as they are.

    uv run python data/gtapcour_datasets/tools/build_data.py \\
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip            # write both
    uv run python data/gtapcour_datasets/tools/build_data.py ... --only gtapcour_3x3
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har
from equilibria.sources import DATA_ROOT

SOURCE = "gtapcour/gtapcour_28x3"  # the 28x3, under the data root: CVR and SCAL


@dataclass(frozen=True)
class Spec:
    version: str  # the RunGTAP version folder in rungtap.7z
    files: dict[str, str]  # our name -> its name in the version folder
    olig: tuple[str, ...]  # OLIG_COMM, in TRAD_COMM order
    sector: dict[str, str]  # oligopoly sector -> its 28x3 analogue
    region: dict[str, str]  # region -> its 28x3 analogue


SPECS = {
    "gtapcour_3x3": Spec(
        "BOOK3X3",
        {"basedata.har": "basedata.har", "sets.har": "SETS.HAR",
         "default.prm": "Default.prm", "baserate.har": "baserate.har"},
        ("mnfcs",),
        {"mnfcs": "lmn"},
        {"USA": "MOR", "EU": "EU", "ROW": "ROW"},
    ),
    "gtapcour_10x10": Spec(
        "TP07",
        {"basedata.har": "basedata.har", "sets.har": "sets.har",
         "default.prm": "default.prm", "baserate.har": "baserate.har"},
        ("PFD", "TXL", "CLG", "I_S", "TRE", "M_E", "OMF"),
        {"PFD": "ofp", "TXL": "txt", "CLG": "wal", "I_S": "mmp", "TRE": "mvt",
         "M_E": "omn", "OMF": "lmn"},
        {"CHN": "MOR", "E_U": "EU", "AUS": "ROW", "NAM": "ROW", "JPN": "ROW",
         "NIE": "ROW", "ASN": "ROW", "SAS": "ROW", "LTN": "ROW", "ROW": "ROW"},
    ),
}  # fmt: skip


def _elements(har: dict[str, HeaderArray], header: str) -> list[str]:
    return [str(e).strip() for e in har[header].array]


def extract(zip_path: Path, spec: Spec, into: Path) -> Path:
    """The version's files out of rungtap.zip > rungtap.7z, into ``into``."""
    with zipfile.ZipFile(zip_path) as z:
        z.extract("rungtap.7z", into)
    names = [f"{spec.version}/{v}" for v in spec.files.values()]
    subprocess.run(["7zz", "x", "-y", f"-o{into}", str(into / "rungtap.7z"), *names],
                   check=True, capture_output=True)  # fmt: skip
    return into / spec.version


def cournot(
    spec: Spec, sets: dict[str, HeaderArray], root: Path
) -> dict[str, np.ndarray]:
    """CVR and SCAL (OLIG x REG) from the 28x3's analogue cells."""
    src = read_har(root / SOURCE / "basedata.har", ["CVR", "SCAL"])
    src_sets = read_har(root / SOURCE / "sets.har", ["H1"])
    src_prm = read_har(root / SOURCE / "default.prm", ["OLIG"])
    trad = _elements(read_har(root / SOURCE / "sets.har", ["H2"]), "H2")
    src_olig = [c for c, o in zip(trad, src_prm["OLIG"].array, strict=True) if o > 0]
    src_reg = _elements(src_sets, "H1")
    reg = _elements(sets, "H1")
    out = {}
    for h in ("CVR", "SCAL"):
        a = np.asarray(src[h].array, dtype=np.float32)
        out[h] = np.array(
            [[a[src_olig.index(spec.sector[i]), src_reg.index(spec.region[r])]
              for r in reg] for i in spec.olig],
            dtype=np.float32,
        )  # fmt: skip
    return out


def build(name: str, spec: Spec, zip_path: Path, root: Path = DATA_ROOT) -> Path:
    out = root / "gtapcour" / name
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = extract(zip_path, spec, Path(tmp))
        raw = {ours: src / theirs for ours, theirs in spec.files.items()}
        sets = read_har(raw["sets.har"])
        trad, reg = _elements(sets, "H2"), _elements(sets, "H1")
        assert set(spec.olig) <= set(trad), (spec.olig, trad)
        assert set(spec.region) == set(reg), (spec.region, reg)

        base = _no_creation(read_har(raw["basedata.har"]))
        extra = cournot(spec, sets, root)
        dims = ["OLIG_COMM", "REG"]
        base["CVR"] = HeaderArray("CVR", "CV_RATIO", "ratio of conjectural variation to firm numbers",
                                  extra["CVR"], dims, [list(spec.olig), reg])  # fmt: skip
        base["SCAL"] = HeaderArray("SCAL", "SCALE", "scale: CDR = SCALE/(1+SCALE)",
                                   extra["SCAL"], dims, [list(spec.olig), reg])  # fmt: skip

        prm = _no_creation(read_har(raw["default.prm"]))
        esbm = prm["ESBM"]
        prm["ESBD"] = HeaderArray("ESBD", prm["ESBD"].coeff_name, prm["ESBD"].long_name,
                                  np.array(esbm.array, dtype=np.float32, copy=True),
                                  prm["ESBD"].set_names, prm["ESBD"].set_elements)  # fmt: skip
        olig = np.array(
            [1.0 if c in spec.olig else 0.0 for c in trad], dtype=np.float32
        )
        prm["OLIG"] = HeaderArray("OLIG", "OLIG", "indicator of imperfect competition",
                                  olig, ["TRAD_COMM"], [trad])  # fmt: skip

        write_har(out / "basedata.har", base)
        write_har(out / "default.prm", prm)
        shutil.copyfile(raw["sets.har"], out / "sets.har")
        shutil.copyfile(raw["baserate.har"], out / "baserate.har")
        _check(raw, out, changed={"basedata.har": {"CVR", "SCAL"},
                                  "default.prm": {"ESBD", "OLIG"}})  # fmt: skip
    return out


def _no_creation(har: dict[str, HeaderArray]) -> dict[str, HeaderArray]:
    """Without the creation headers (XXCD, XXCR, XXHS): our writer gives XXCR
    strings of another length, which gtapcour.exe refuses to read."""
    return {h: a for h, a in har.items() if not h.startswith("XX")}


def _check(raw: dict[str, Path], out: Path, changed: dict[str, set[str]]) -> None:
    """Every header of the source reads back with the same values and sets."""
    for f in ("basedata.har", "default.prm"):
        before, after = _no_creation(read_har(raw[f])), read_har(out / f)
        assert set(after) == set(before) | changed.get(f, set()), (
            f,
            set(after) ^ set(before),
        )
        for h, a in before.items():
            if h in changed.get(f, set()):
                continue
            b = after[h]
            assert a.array.dtype == b.array.dtype and np.array_equal(
                a.array, b.array
            ), (f, h)
            assert a.set_elements == b.set_elements, (f, h)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rungtap-zip", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=sorted(SPECS))
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = ap.parse_args(argv)
    for name in args.only or SPECS:
        print(
            f"built {build(name, SPECS[name], args.rungtap_zip.expanduser(), args.data_root)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

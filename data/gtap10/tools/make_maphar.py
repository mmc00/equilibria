"""maphar.dat (GTAPAgg2's mapping in HAR) from a FlexAgg/.agg text file, for runagg.bat."""

import sys
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    agg, sets_har, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    lines = agg.read_text(encoding="latin-1").splitlines()
    marks = [i for i, l in enumerate(lines) if l.startswith("=")]
    assert len(marks) == 12

    def sect(k):
        a, b = marks[2 * (k - 1)], marks[2 * (k - 1) + 1]
        return [l for l in lines[a + 1 : b] if l.strip() and not l.startswith("!")]

    new = {k: [l.split("&")[0].strip() for l in sect(k)] for k in (1, 3, 5)}
    old = {
        k: {l.split()[0]: l.split("&")[-1].strip() for l in sect(k)} for k in (2, 4, 6)
    }
    fac = [[p.strip() for p in l.split("&")] for l in sect(5)]
    d = read_har(sets_har)

    def strs(name, long, items):
        return HeaderArray(
            name=name,
            coeff_name=name,
            long_name=long,
            array=np.array(items, dtype=object),
            set_names=[],
            set_elements=[],
        )

    def mapping(name, long, dsets, m):
        codes = [str(c).strip() for c in d[dsets].array]
        missing = [c for c in codes if c not in m]
        assert not missing, (name, missing)
        return strs(name, long, [m[c] for c in codes])

    etre = np.array(
        [0.0 if f[1] == "mobile" else float(f[2]) for f in fac], dtype=np.float32
    )
    # GTAP 6 knows mobile and sluggish only: a sluggish factor is SLUG 1 whatever
    # its ETRAE (NatRes, -0.001, is sector-specific in GTAP 7)
    slug = np.array([1 if f[1] == "sluggish" else 0 for f in fac], dtype=np.int32)
    H = {
        "H1": strs("H1", "Set REG regions", new[3]),
        "H2": strs("H2", "Set TRAD_COMM traded commodities", new[1]),
        "H6": strs("H6", "Set ENDW_COMM endowment commodities", new[5]),
        "DREG": mapping("DREG", "Mapping REG to aggregate regions", "H1", old[4]),
        "DCOM": mapping("DCOM", "Mapping TRAD_COMM to aggregate", "H2", old[2]),
        "DEND": mapping("DEND", "Mapping ENDW_COMM to aggregate", "H6", old[6]),
        "ETRE": HeaderArray(
            name="ETRE",
            coeff_name="ETRAE",
            long_name="CET elasticity of transformation",
            array=etre,
            set_names=["ENDW_COMM"],
            set_elements=[new[5]],
        ),
        "SLUG": HeaderArray(
            name="SLUG",
            coeff_name="SLUG",
            long_name="Sluggishness flag",
            array=slug.reshape(-1, 1),
            set_names=[],
            set_elements=[],
        ),
    }
    write_har(out, H)
    back = read_har(out)
    print(
        out.name,
        {k: back[k].array.shape for k in back},
        "ETRE",
        back["ETRE"].array,
        "SLUG",
        back["SLUG"].array,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

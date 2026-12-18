"""Write GTAPAgg2 .agg files for the six equilibria sizes from GTAP 10A's default.agg."""

import re
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    SRC = Path(argv[0])
    OUT = Path(argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    text = SRC.read_text(encoding="latin-1")
    lines = text.splitlines()
    marks = [i for i, l in enumerate(lines) if l.startswith("=")]
    assert len(marks) == 12, len(marks)

    def body(k):  # section k (1..6) content lines
        a, b = marks[2 * (k - 1)], marks[2 * (k - 1) + 1]
        return lines[a + 1 : b]

    def old(k):  # (code, description) of sections 2 and 4
        out = []
        for l in body(k):
            if l.startswith("!") or not l.strip():
                continue
            left = l.split("&")[0]
            code, desc = (
                left.strip().split(None, 1)
                if " " in left.strip()
                else (left.strip(), "")
            )
            out.append((code, desc.strip()))
        return out

    SECT, REG = old(2), old(4)
    sect_codes = [c for c, _ in SECT]
    reg_codes = [c for c, _ in REG]

    EU = [
        "aut",
        "bel",
        "bgr",
        "hrv",
        "cyp",
        "cze",
        "dnk",
        "est",
        "fin",
        "fra",
        "deu",
        "grc",
        "hun",
        "irl",
        "ita",
        "lva",
        "ltu",
        "lux",
        "mlt",
        "nld",
        "pol",
        "prt",
        "rou",
        "svk",
        "svn",
        "esp",
        "swe",
        "gbr",
    ]
    LATAM = [
        "mex",
        "arg",
        "bol",
        "bra",
        "chl",
        "col",
        "ecu",
        "pry",
        "per",
        "ury",
        "ven",
        "xsm",
        "cri",
        "gtm",
        "hnd",
        "nic",
        "pan",
        "slv",
        "xca",
        "dom",
        "jam",
        "pri",
        "tto",
        "xcb",
    ]
    SSA = [
        "ben",
        "bfa",
        "cmr",
        "civ",
        "gha",
        "gin",
        "nga",
        "sen",
        "tgo",
        "xwf",
        "xcf",
        "xac",
        "eth",
        "ken",
        "mdg",
        "mwi",
        "mus",
        "moz",
        "rwa",
        "tza",
        "uga",
        "zmb",
        "zwe",
        "xec",
        "bwa",
        "nam",
        "zaf",
        "xsc",
    ]

    S3 = {
        "Food": "pdr wht gro v_f osd c_b pfb ocr ctl oap rmk wol frs fsh cmt omt vol mil pcr sgr ofd b_t",
        "Mnfcs": "coa oil gas oxt tex wap lea lum ppp p_c chm bph rpp nmm i_s nfm fmp ele eeq ome mvh otn omf",
        "Svces": "ely gdt wtr cns trd afs otp wtp atp whs cmn ofi ins rsa obs ros osg edu hht dwe",
    }
    S5 = {
        "Agri": "pdr wht gro v_f osd c_b pfb ocr ctl oap rmk wol frs fsh",
        "Food": "cmt omt vol mil pcr sgr ofd b_t",
        "Energy": "coa oil gas p_c ely gdt",
        "Manuf": "oxt tex wap lea lum ppp chm bph rpp nmm i_s nfm fmp ele eeq ome mvh otn omf",
        "Svces": "wtr cns trd afs otp wtp atp whs cmn ofi ins rsa obs ros osg edu hht dwe",
    }
    S10 = {
        "Rice": "pdr pcr",
        "Crops": "wht gro v_f osd c_b pfb ocr",
        "Livestock": "ctl oap rmk wol",
        "FoodProc": "cmt omt vol mil sgr ofd b_t",
        "Energy": "coa oil gas p_c ely gdt",
        "Textiles": "tex wap lea",
        "Chem": "chm bph rpp",
        "Manuf": "oxt lum ppp nmm i_s nfm fmp ele eeq ome mvh otn omf",
        "ForestFish": "frs fsh",
        "Svces": "wtr cns trd afs otp wtp atp whs cmn ofi ins rsa obs ros osg edu hht dwe",
    }
    S15 = {
        "Rice": "pdr pcr",
        "Grains": "wht gro",
        "VegFruit": "v_f",
        "OtherCrops": "osd c_b pfb ocr",
        "Livestock": "ctl oap rmk wol",
        "ForestFish": "frs fsh",
        "Energy": "coa oil gas p_c ely gdt",
        "MeatDairy": "cmt omt mil",
        "OtherFood": "vol sgr ofd b_t",
        "Textiles": "tex wap lea",
        "Chemicals": "chm bph rpp",
        "Metals": "oxt nmm i_s nfm fmp",
        "MachEq": "lum ppp ele eeq ome mvh otn omf",
        "Construction": "cns",
        "Services": "wtr trd afs otp wtp atp whs cmn ofi ins rsa obs ros osg edu hht dwe",
    }
    S20 = {
        "Rice": "pdr pcr",
        "Restofagri": "wht gro osd c_b pfb ctl oap wol",
        "VegFruits": "v_f",
        "CropsNe": "ocr",
        "Milk": "rmk",
        "ForestryW": "frs",
        "Fishing": "fsh",
        "Otherm": "coa oil gas oxt",
        "MeatProd": "cmt omt",
        "VegOilFat": "vol",
        "Sugar": "sgr",
        "FoodProd": "mil ofd",
        "BevTobacco": "b_t",
        "Textiles": "tex wap lea",
        "PaperProd": "lum ppp",
        "Chem": "p_c chm bph rpp nmm",
        "Mmetales": "i_s nfm fmp",
        "Compu": "ele",
        "ElMaEq": "eeq ome mvh otn omf",
        "Services": "ely gdt wtr cns trd afs otp wtp atp whs cmn ofi ins rsa obs ros osg edu hht dwe",
    }

    def regs(spec, rest):
        m = {k: v.split() if isinstance(v, str) else v for k, v in spec.items()}
        used = {c for v in m.values() for c in v}
        m[rest] = [c for c in reg_codes if c not in used]
        return m

    EU27 = [c for c in EU if c != "gbr"]
    R3 = regs({"USA": "usa", "EU_28": EU}, "ROW")
    R4 = regs({"USA": "usa", "EU_28": EU, "EGY": "egy"}, "ROW")
    R5 = regs({"USA": "usa", "EU_28": EU, "CHN": "chn", "LatinAmer": LATAM}, "ROW")
    R7 = regs(
        {
            "USA": "usa",
            "EU_28": EU,
            "CHN": "chn",
            "JPN": "jpn",
            "IND": "ind",
            "SSA": SSA,
        },
        "ROW",
    )
    R10 = regs(
        {
            "USA": "usa",
            "CAN": "can",
            "MEX": "mex",
            "EU_28": EU27,
            "GBR": "gbr",
            "CHN": "chn",
            "JPN": "jpn",
            "IND": "ind",
            "BRA": "bra",
        },
        "ROW",
    )
    R41 = regs(
        {
            "USA": "usa",
            "CAN": "can",
            "MEX": "mex",
            "EU_28": EU27,
            "GBR": "gbr",
            "CHE": "che",
            "RUS": "rus",
            "CHN": "chn",
            "JPN": "jpn",
            "KOR": "kor",
            "IND": "ind",
            "IDN": "idn",
            "THA": "tha",
            "VNM": "vnm",
            "MYS": "mys",
            "AUS": "aus",
            "NZL": "nzl",
            "ARG": "arg",
            "BRA": "bra",
            "CHL": "chl",
            "COL": "col",
            "PER": "per",
            "URY": "ury",
            "PRY": "pry",
            "SEAsia": "brn khm lao phl sgp xse",
            "EastAsia": "hkg mng twn xea",
            "SouthAsia": "bgd npl pak lka xsa",
            "CentralAmer": "cri gtm hnd nic pan slv xca",
            "Caribbean": "dom jam pri tto xcb",
            "SAU": "sau",
            "ARE": "are",
            "ISR": "isr",
            "EGY": "egy",
            "MENA": "bhr irn jor kwt omn qat tur xws mar tun xnf",
            "ZAF": "zaf",
            "NGA": "nga",
            "SSA": [c for c in SSA if c not in ("zaf", "nga")],
            "EFTA": "nor xef",
            "EasternEur": "alb blr ukr xee xer",
            "CentralAsia": "kaz kgz tjk xsu arm aze geo",
        },
        "ROW",
    )
    SIZES = {
        "3x3": (S3, R3),
        "3x4": (S3, R4),
        "5x5": (S5, R5),
        "10x7": (S10, R7),
        "15x10": (S15, R10),
        "20x41": (S20, R41),
    }

    def invert(m, codes, what):
        inv = {}
        for k, v in m.items():
            for c in v.split() if isinstance(v, str) else v:
                assert c in codes, f"{what}: unknown code {c}"
                assert c not in inv, f"{what}: {c} twice"
                inv[c] = k
        missing = [c for c in codes if c not in inv]
        assert not missing, f"{what}: unmapped {missing}"
        return inv

    def section_new(m):
        return [f"{k:<12} & {k}" for k in m]

    def section_old(pairs, inv):
        return [f"{c:<14} {d} & {inv[c]}" for c, d in pairs]

    for size, (sm, rm) in SIZES.items():
        si, ri = (
            invert(sm, sect_codes, size + " sectors"),
            invert(rm, reg_codes, size + " regions"),
        )
        new = {
            1: section_new(sm),
            2: section_old(SECT, si),
            3: section_new(rm),
            4: section_old(REG, ri),
        }
        out = lines[: marks[0] + 1]
        for k in range(1, 7):
            a, b = marks[2 * (k - 1)], marks[2 * (k - 1) + 1]
            if k > 1:
                out += lines[marks[2 * (k - 2) + 1] + 1 : a + 1]
            out += new.get(k, lines[a + 1 : b]) + [lines[b]]
        out += lines[marks[11] + 1 :]
        (OUT / f"gtap10_{size}.agg").write_text(
            "\r\n".join(out) + "\r\n", encoding="latin-1"
        )
        print(
            size,
            len(sm),
            "sectors x",
            len(rm),
            "regions; ROW holds",
            len(rm.get("ROW", [])),
            "codes",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

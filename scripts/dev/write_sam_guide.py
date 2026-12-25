"""Write the SAM tables and drawings of the guides from the data in the repo.

    uv run python scripts/dev/write_sam_guide.py           # rewrite the pages
    uv run python scripts/dev/write_sam_guide.py --check   # fail if a page is old

Every SAM is added up to the accounts of ``FLOWS``, the mother SAM, checked to balance and
to have no flow that the mother SAM does not have, and written in percent of GDP. The text
between the markers ``<!-- sam:NAME -->`` and ``<!-- /sam -->`` of ``PAGES`` is replaced,
and the drawings go to ``DRAWINGS``.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.babel.har.reader import read_har
from equilibria.templates.data.pep import load_pep_sam
from equilibria.templates.horridge_simple.data import load_simple
from equilibria.templates.simple_open.sam import load_sam

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/site/guide"
DRAWINGS = ROOT / "docs/assets/sam"
PAGES = tuple(
    GUIDE / f"{name}.md"
    for name in (
        "sam_accounts", "templates", "pep_quickstart", "manage_quickstart",
        "gtap_quickstart", "gtap6_quickstart", "gtapcour_quickstart",
    )
)  # fmt: skip
DATA = ROOT / "data"
MANAGE = DATA / "manage/gha_gtap9/BaseBridge_GHA_GTAP_9.gdx"

Flows = dict[tuple[str, str], float]

#: The mother SAM: (who receives, who pays) -> the code of the flow.
ACCOUNTS = {
    "ACT": "activities",
    "COM": "commodities",
    "FAC": "factors",
    "REG": "regional household",
    "HHD": "households",
    "ENT": "enterprises",
    "GOV": "government",
    "TAX": "taxes",
    "INV": "saving and investment",
    "STK": "stocks",
    "DEBT": "interest on debt",
    "ROW": "rest of the world",
}
FLOWS = {
    ("ACT", "COM"): "Q",
    ("COM", "ACT"): "IO",
    ("COM", "COM"): "MG",
    ("COM", "HHD"): "C",
    ("COM", "GOV"): "G",
    ("COM", "INV"): "I",
    ("COM", "STK"): "DS",
    ("COM", "ROW"): "E",
    ("FAC", "ACT"): "VA",
    ("REG", "FAC"): "YF",
    ("REG", "TAX"): "T",
    ("HHD", "FAC"): "YF",
    ("HHD", "REG"): "SP",
    ("HHD", "ENT"): "DV",
    ("HHD", "GOV"): "TR",
    ("HHD", "DEBT"): "IN",
    ("HHD", "ROW"): "TR",
    ("ENT", "FAC"): "YF",
    ("ENT", "HHD"): "TR",
    ("ENT", "GOV"): "TR",
    ("GOV", "REG"): "SP",
    ("GOV", "HHD"): "TR",
    ("GOV", "ENT"): "TR",
    ("GOV", "TAX"): "T",
    ("GOV", "DEBT"): "IN",
    ("GOV", "ROW"): "TR",
    ("TAX", "ACT"): "T",
    ("TAX", "COM"): "T",
    ("TAX", "FAC"): "T",
    ("TAX", "HHD"): "T",
    ("TAX", "ENT"): "T",
    ("INV", "FAC"): "DP",
    ("INV", "REG"): "S",
    ("INV", "HHD"): "S",
    ("INV", "ENT"): "S",
    ("INV", "GOV"): "S",
    ("INV", "ROW"): "SF",
    ("STK", "INV"): "DS",
    ("DEBT", "HHD"): "IN",
    ("DEBT", "GOV"): "IN",
    ("DEBT", "ROW"): "IN",
    ("ROW", "COM"): "M",
    ("ROW", "FAC"): "YF",
    ("ROW", "HHD"): "TR",
    ("ROW", "ENT"): "DV",
    ("ROW", "GOV"): "TR",
    ("ROW", "DEBT"): "IN",
}


#: theme -> code -> what the column pays the row for
CODES = {
    "Production": {
        "Q": "what the sectors sell",
        "IO": "intermediate inputs",
        "VA": "value added: wages, profits, rents",
        "MG": "trade and transport margins",
    },
    "Demand and trade": {
        "C": "private consumption",
        "G": "public consumption",
        "I": "investment",
        "DS": "stock changes",
        "E": "exports",
        "M": "imports",
    },
    "Income": {
        "YF": "factor income, profits included",
        "SP": "what the region gives to private and to public spending",
        "DV": "dividends",
        "TR": "transfers",
        "IN": "interest",
    },
    "Taxes": {"T": "taxes less subsidies, paid to TAX and then to who collects them"},
    "Saving": {
        "S": "saving",
        "DP": "depreciation",
        "SF": "foreign saving: imports and payments abroad less receipts",
    },
}


def add_up(cells: Mapping, account: Callable[..., str | None]) -> Flows:
    """The cells added up to the mother accounts; ``account`` gives None for a total."""
    out: defaultdict[tuple[str, str], float] = defaultdict(float)
    for (row, col), value in cells.items():
        r, c = account(row), account(col)
        if r and c:
            out[r, c] += value
    return dict(out)


def simple_open() -> Flows:
    sam = load_sam(DATA / "stdcge/hosoe_2x2/sam.csv")
    names = {"IDT": "TAX", "TRF": "TAX", "HOH": "HHD", "GOV": "GOV", "INV": "INV"}
    names |= {"EXT": "ROW"} | dict.fromkeys(sam.factors, "FAC")
    cells = {(r, c): sam.cell(r, c) for r in sam.accounts for c in sam.accounts}
    flows = add_up(cells, lambda a: names.get(a, "COM"))
    # one account per good is both the sector and the commodity: split what it pays
    flows["COM", "ACT"] = flows.pop(("COM", "COM"))
    flows["FAC", "ACT"] = flows.pop(("FAC", "COM"))
    tariff = sum(sam.cell("TRF", g) for g in sam.goods)
    flows["TAX", "ACT"] = flows["TAX", "COM"] - tariff
    flows["TAX", "COM"] = tariff
    flows["ACT", "COM"] = sum(flows[r, "ACT"] for r in ("COM", "FAC", "TAX"))
    # the household pays its income tax straight to the government
    flows["TAX", "HHD"] = flows.pop(("GOV", "HHD"))
    flows["GOV", "TAX"] += flows["TAX", "HHD"]
    return flows


def pep() -> Flows:
    taxes = {"TI", "TM", "TD", "USK", "SK", "CAP", "LAND"}
    agents = {"GVT": "GOV", "ROW": "ROW", "FIRM": "ENT"}
    names = {"L": "FAC", "K": "FAC", "J": "ACT", "I": "COM", "X": "COM"}
    other = {"INV": "INV", "VSTK": "STK", "TOT": None}

    def account(a: tuple[str, str]) -> str | None:
        category, element = a
        if category == "AG":  # AG.USK is the payroll tax on USK, not an agent
            return "TAX" if element in taxes else agents.get(element, "HHD")
        return other[element] if category == "OTH" else names[category]

    cells = {((k[0], k[1]), (k[2], k[3])): v for k, v in load_pep_sam().records}
    flows = add_up(cells, account)
    # the tax on production goes straight to the government
    tax = flows.pop(("GOV", "ACT"))
    flows["TAX", "ACT"] += tax
    flows["GOV", "TAX"] += tax
    tax = flows.pop(("GOV", "COM"))  # the tax on exports, paid by X
    flows["TAX", "COM"] += tax
    flows["GOV", "TAX"] += tax
    return flows


def manage() -> Flows:
    names = {
        "a": "ACT", "c": "COM", "f": "FAC", "h": "HHD", "e": "ENT", "g": "GOV",
        "t": "TAX", "i": "INV", "w": "ROW", "debt_0": "DEBT",
    }  # fmt: skip
    cells = read_parameter_values(read_gdx(MANAGE), "SAM0")
    return add_up(cells, lambda a: names[a.split("-")[0]])


def _region(folder: str, region: str) -> Callable[..., np.ndarray]:
    """``v(header, axis)``: a header at ``region`` on its ``axis`` (the last by default)."""
    headers = read_har(DATA / folder / "basedata.har")
    regions = [str(r).strip() for r in headers["SAVE"].set_elements[0]]
    k = regions.index(region)

    def v(name: str, axis: int = -1) -> np.ndarray:
        return np.take(np.asarray(headers[name].array, dtype=float), k, axis=axis)

    return v


def _gtap(**x: float) -> Flows:
    """The flows both GTAP versions have, from the totals of one region."""
    taxes = x["tax_act"] + x["tax_com"] + x["tax_fac"]
    return {
        ("ACT", "COM"): x["output"],
        ("COM", "ACT"): x["inputs"],
        ("COM", "HHD"): x["private"],
        ("COM", "GOV"): x["public"],
        ("COM", "INV"): x["investment"],
        ("COM", "ROW"): x["exports"],
        ("FAC", "ACT"): x["factors"],
        ("TAX", "ACT"): x["tax_act"],
        ("TAX", "COM"): x["tax_com"],
        ("TAX", "FAC"): x["tax_fac"],
        ("REG", "FAC"): x["factors"] - x["tax_fac"] - x["depreciation"],
        ("REG", "TAX"): taxes,
        ("HHD", "REG"): x["private"],
        ("GOV", "REG"): x["public"],
        ("INV", "REG"): x["saving"],
        ("INV", "FAC"): x["depreciation"],
        ("INV", "ROW"): x["imports"] - x["exports"],
        ("ROW", "COM"): x["imports"],
    }


def gtap7(folder: str = "gtap7/nus333") -> Flows:
    v = _region(folder, "USA")
    p = {u: (v(f"VD{u}P") + v(f"VM{u}P")).sum() for u in "FPGI"}
    b = {u: (v(f"VD{u}B") + v(f"VM{u}B")).sum() for u in "FPGI"}
    sales, fob = v("VXSB", 1).sum(), v("VFOB", 1).sum()
    cif, landed = v("VCIF").sum(), v("VMSB").sum()
    return _gtap(
        output=v("MAKS").sum(), inputs=p["F"],
        private=p["P"], public=p["G"], investment=p["I"],
        factors=v("EVFB").sum(), tax_act=(v("EVFP") - v("EVFB")).sum(),
        tax_com=(v("MAKB") - v("MAKS")).sum() + sum(p.values()) - sum(b.values())
        + fob - sales + landed - cif,
        tax_fac=(v("EVFB") - v("EVOS")).sum(),
        saving=float(v("SAVE")), depreciation=float(v("VDEP")),
        exports=fob + v("VST").sum(), imports=cif,
    )  # fmt: skip


def gtap6(folder: str = "gtap6/gtap6_3x3", region: str = "USA") -> Flows:
    v = _region(folder, region)
    firms = v("VDFA") + v("VIFA")  # the last producer is CGDS, investment
    final = {u: (v(f"VD{u}A") + v(f"VI{u}A")).sum() for u in "PG"}
    market = sum((v(f"VD{u}M") + v(f"VI{u}M")).sum() for u in "PGF")
    fob = v("VXWD", 1).sum()
    cif = v("VIWS").sum()
    sales = sum(v(f"VD{u}M").sum() for u in "PGF") + v("VXMD", 1).sum() + v("VST").sum()
    costs = firms[:, :-1].sum() + v("EVFA").sum()
    return _gtap(
        output=costs, inputs=firms[:, :-1].sum(),
        private=final["P"], public=final["G"], investment=firms[:, -1].sum(),
        factors=v("VFM").sum(), tax_act=(v("EVFA") - v("VFM")).sum(),
        tax_com=sales - costs + firms.sum() + sum(final.values()) - market
        + fob - v("VXMD", 1).sum() + v("VIMS").sum() - cif,
        tax_fac=v("VFM").sum() - v("EVOA").sum(),
        saving=float(v("SAVE")), depreciation=float(v("VDEP")),
        exports=fob + v("VST").sum(), imports=cif,
    )  # fmt: skip


def gtapcour() -> Flows:
    return gtap6("gtapcour/gtapcour_28x3", "MOR")


def horridge_simple() -> Flows:
    data = load_simple("horridge_simple")
    n = len(data.inds)
    use = data.use
    final = dict(zip(data.users[n:], use[:, :, n:].sum((0, 1)), strict=True))
    return {
        ("ACT", "COM"): use[:, 0].sum(),
        ("COM", "ACT"): use[:, :, :n].sum(),
        ("COM", "HHD"): final["Hou"],
        ("COM", "GOV"): final["Gov"],
        ("COM", "INV"): final["Inv"],
        ("COM", "ROW"): final["Exp"],
        ("FAC", "ACT"): data.factor.sum(),
        ("ROW", "COM"): use[:, 1].sum(),
    }


@dataclass(frozen=True)
class Model:
    title: str
    build: Callable[[], Flows]
    names: Mapping[str, str]  # mother account -> its name in the file of the model
    balanced: tuple[str, ...] = tuple(ACCOUNTS)


GTAP6_NAMES = {
    "ACT": "`PROD_COMM`", "COM": "`TRAD_COMM`", "FAC": "`ENDW_COMM`",
    "REG": "`REG`", "HHD": "`VDPA`, `VIPA`", "GOV": "`VDGA`, `VIGA`",
    "TAX": "two prices of a flow", "INV": "`CGDS`, `SAVE`, `VDEP`",
    "ROW": "the other regions",
}  # fmt: skip
MODELS = {
    "simple_open": Model("simple_open", simple_open, {
        "ACT": "`BRD`, `MLK`", "COM": "`BRD`, `MLK`", "FAC": "`CAP`, `LAB`",
        "HHD": "`HOH`", "GOV": "`GOV`", "TAX": "`IDT`, `TRF`", "INV": "`INV`",
        "ROW": "`EXT`",
    }),
    "pep": Model("PEP-1-1", pep, {
        "ACT": "`J`", "COM": "`I`, `X`", "FAC": "`L`, `K`",
        "HHD": "`AG.HRP`, `AG.HUP`, `AG.HRR`, `AG.HUR`", "ENT": "`AG.FIRM`",
        "GOV": "`AG.GVT`", "TAX": "`AG.TI`, `AG.TM`, `AG.TD`, `AG.`factor",
        "INV": "`OTH.INV`", "STK": "`OTH.VSTK`", "ROW": "`AG.ROW`",
    }),
    "manage": Model("MANAGE-WB", manage, {
        "ACT": "`a-*`", "COM": "`c-*`", "FAC": "`f-*`", "HHD": "`h-*`",
        "ENT": "`e-*`", "GOV": "`g-*`", "TAX": "`t-*`", "INV": "`i-*`",
        "DEBT": "`debt_0`", "ROW": "`w-*`",
    }),
    "gtap7": Model("GTAP 7", gtap7, {
        "ACT": "`ACTS`", "COM": "`COMM`", "FAC": "`ENDW`", "REG": "`REG`",
        "HHD": "`VDPP`, `VMPP`", "GOV": "`VDGP`, `VMGP`",
        "TAX": "two prices of a flow", "INV": "`VDIP`, `VMIP`, `SAVE`, `VDEP`",
        "ROW": "the other regions",
    }),
    "gtap6": Model("GTAP 6.2", gtap6, GTAP6_NAMES),
    "gtapcour": Model("GTAPCOUR", gtapcour, GTAP6_NAMES),
    "horridge_simple": Model("SIMPLE", horridge_simple, {
        "ACT": "`IND`", "COM": "`COM`", "FAC": "`Capital`, `Labor`", "HHD": "`Hou`",
        "GOV": "`Gov`", "INV": "`Inv`", "ROW": "`Exp`, `imp`",
    }, balanced=("ACT", "COM")),
}  # fmt: skip
#: The models of one country; the others read GEMPACK's files.
COUNTRY = ("simple_open", "pep", "manage")
#: IEEM has a reader and no model: the ten groups of its Excel.
IEEM = {
    "ACT": "activities", "COM": "commodities, margins", "FAC": "factors",
    "HHD": "households", "ENT": "enterprises", "GOV": "government",
    "TAX": "no group of its own", "INV": "savings, investment",
    "ROW": "rest of the world",
}  # fmt: skip


def flows_of(name: str) -> Flows:
    """The flows of one model, without what is zero but for rounding."""
    flows = MODELS[name].build()
    return {k: v for k, v in flows.items() if abs(v) > 1e-6 * gdp(flows)}


def gdp(flows: Flows) -> float:
    uses = sum(flows.get(("COM", u), 0.0) for u in ("HHD", "GOV", "INV", "STK", "ROW"))
    return uses - flows["ROW", "COM"]


def problems(flows: Flows, balanced: Iterable[str] = ACCOUNTS) -> list[str]:
    """The flows the mother SAM does not have, and the accounts that do not balance."""
    size = gdp(flows)
    out = [f"{k}: not in the mother SAM" for k in flows if k not in FLOWS]
    for a in balanced:
        gap = sum(v for k, v in flows.items() if k[0] == a)
        gap -= sum(v for k, v in flows.items() if k[1] == a)
        if abs(gap) > 1e-5 * size:
            out.append(f"{a}: {100 * gap / size:.4f} % of GDP apart")
    return out


def rows(cells: Iterable[Iterable[str]]) -> str:
    """A Markdown table; the first row is the header."""
    lines = ["| " + " | ".join(row) + " |" for row in cells]
    lines.insert(1, "|---" * (lines[0].count(" | ") + 1) + "|")
    return "\n".join(lines)


def matrix(cells: Mapping[tuple[str, str], str], names: Mapping[str, str]) -> str:
    """The accounts in use, with the totals if ``cells`` has them."""
    used = [a for a in (*ACCOUNTS, "Total") if any(a in k for k in cells)]
    out = [["receives ↓ pays →", *used]]
    for r in used:
        label = f"**{r}** {ACCOUNTS.get(r, '')}".strip()
        label += f": {names[r]}" if r in names else ""
        out.append([label, *(cells.get((r, c), "") for c in used)])
    return rows(out)


def model_matrix(name: str) -> str:
    flows = flows_of(name)
    if bad := problems(flows, MODELS[name].balanced):
        raise ValueError(f"{name}: " + "; ".join(bad))
    total: defaultdict[tuple[str, str], float] = defaultdict(float)
    for (r, c), v in flows.items():
        total[r, "Total"] += v
        total["Total", c] += v
    size = gdp(flows)
    cells = {k: f"{100 * v / size:.1f}" for k, v in {**flows, **total}.items()}
    return matrix(cells, MODELS[name].names)


def names_table(models: Mapping[str, Mapping[str, str]]) -> str:
    """One column per model, with only the accounts that one of them has."""
    out = [["Account", *models]]
    for a, text in ACCOUNTS.items():
        if any(a in names for names in models.values()):
            out.append([f"**{a}** {text}", *(n.get(a, "") for n in models.values())])
    return rows(out)


def tables() -> dict[str, str]:
    legend = [["", "Code", "The column pays the row for"]]
    for theme, codes in CODES.items():
        for k, (code, text) in enumerate(codes.items()):
            legend.append([f"**{theme}**" if k == 0 else "", code, text])
    country = {MODELS[m].title: MODELS[m].names for m in COUNTRY}
    gempack = {
        "GTAP 7": MODELS["gtap7"].names,
        "GTAP 6.2 and GTAPCOUR": GTAP6_NAMES,
        "SIMPLE": MODELS["horridge_simple"].names,
    }
    return {
        "mother": matrix(FLOWS, {}),
        "legend": rows(legend),
        "names_country": names_table({**country, "IEEM (raw Excel)": IEEM}),
        "names_gempack": names_table(gempack),
        **{name: model_matrix(name) for name in MODELS},
    }


def render(pages: Mapping[Path, str]) -> dict[Path, str]:
    """The text of each page with its tables; every table must be in some page."""
    body = tables()
    used: set[str] = set()

    def fill(match: re.Match[str]) -> str:
        used.add(match[1])
        return f"<!-- sam:{match[1]} -->\n\n{body[match[1]]}\n\n<!-- /sam -->"

    pattern = re.compile(r"<!-- sam:(\w+) -->\n.*?<!-- /sam -->", re.S)
    out = {page: pattern.sub(fill, text) for page, text in pages.items()}
    if missing := set(body) - used:
        raise ValueError(f"no page has the tables {sorted(missing)}")
    return out


# --- the drawing: who pays whom, the same map for every model ---------------------------

BOXES = {
    "ACT": (10, 60, "sectors"), "FAC": (200, 60, "labor, capital, land"),
    "MID": (390, 60, ""), "TAX": (390, 165, "taxes"), "HHD": (580, 60, "households"),
    "GOV": (580, 150, "government"), "INV": (580, 235, "saving = investment"),
    "ROW": (580, 320, "rest of the world"), "STK": (150, 270, "stocks"),
    "DEBT": (270, 270, "interest"), "COM": (10, 415, "goods and services"),
}  # fmt: skip
SMALL = ("STK", "DEBT")
COLORS = {
    "sales and inputs": "#3b82c4", "income": "#2f9e6e", "taxes": "#c8553d",
    "saving": "#8b62c9", "spending and trade": "#d9822b",
}  # fmt: skip
#: (who receives, who pays), kind, path, where its label goes, its words in the mother map.
#: MID is ENT or REG: no model has both.
ARROWS = [
    (("ACT", "COM"), "sales and inputs", "M35 415 V104", (41, 225, "start"), "sales"),
    (("COM", "ACT"), "sales and inputs", "M85 104 V415", (91, 285, "start"), "inputs"),
    (("FAC", "ACT"), "income", "M140 82 H200", (168, 76, "middle"), "wages"),
    (("MID", "FAC"), "income", "M330 82 H390", (358, 76, "middle"), "income"),
    (("HHD", "MID"), "income", "M520 82 H580", (548, 76, "middle"), "income"),
    (("HHD", "FAC"), "income", "M265 60 V28 H645 V60", (455, 22, "middle"), "income"),
    (("GOV", "MID"), "income", "M520 90 H552 V164 H580", (565, 159, "middle"), ""),
    (("INV", "MID"), "saving", "M520 98 H536 V257 H580", (558, 251, "middle"), "save"),
    (("TAX", "ACT"), "taxes", "M125 104 V180 H390", (225, 174, "middle"), "taxes"),
    (("TAX", "FAC"), "taxes", "M265 104 V196 H390", (330, 211, "middle"), "taxes"),
    (("TAX", "COM"), "taxes", "M440 415 V209", (446, 330, "start"), "taxes"),
    (("TAX", "MID"), "taxes", "M420 104 V165", (414, 140, "end"), "taxes"),
    (("TAX", "HHD"), "taxes", "M600 104 V128 H508 V165", (576, 123, "middle"), "taxes"),
    (("GOV", "TAX"), "income", "M520 184 H580", (560, 200, "middle"), "taxes"),
    (("REG", "TAX"), "income", "M450 165 V104", (456, 146, "start"), "taxes"),
    (("COM", "HHD"), "spending and trade", "M710 74 H780 V415", (716, 69, "start"), "spend"),
    (("COM", "GOV"), "spending and trade", "M710 164 H780 V415", (716, 159, "start"), "spend"),
    (("COM", "INV"), "spending and trade", "M710 249 H780 V415", (716, 244, "start"), "invest"),
    (("COM", "ROW"), "spending and trade", "M710 334 H780 V415", (716, 329, "start"), "exports"),
    (("ROW", "COM"), "spending and trade", "M645 415 V364", (653, 397, "start"), "imports"),
    (("INV", "HHD"), "saving", "M710 92 H756 V267 H710", (716, 106, "start"), "save"),
    (("INV", "GOV"), "saving", "M710 182 H756 V267 H710", (716, 196, "start"), "save"),
    (("INV", "ROW"), "saving", "M645 320 V279", (653, 306, "start"), "foreign saving"),
]  # fmt: skip


def drawing(name: str) -> str:
    """The map of a model, its flows in percent of GDP; ``mother`` has words instead."""
    if name == "mother":
        values: dict[tuple[str, str], float] = {}
        has, title = set(ACCOUNTS), "every account"
    else:
        flows = flows_of(name)
        values = {k: 100 * v / gdp(flows) for k, v in flows.items()}
        has, title = set(MODELS[name].names), MODELS[name].title
    middle = [a for a in ("ENT", "REG") if a in has] or ["ENT", "REG"]
    text = f'role="img" aria-label="Who pays whom: {title}"'
    out = [
        f'<svg viewBox="0 0 800 490" {text} style="width:100%;height:auto;margin-bottom:1rem">'
    ]
    for k, color in enumerate(COLORS.values()):
        out.append(
            f'<marker id="sam-{name}-{k}" viewBox="0 0 8 8" refX="7" refY="4" '
            f'markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0 0 L8 4 L0 8 Z" fill="{color}"/></marker>'
        )
    labels = []
    for (r, c), kind, path, (x, y, anchor), words in ARROWS:
        ends = [(a, b) for a in _slot(r, middle) for b in _slot(c, middle)]
        found = [values[e] for e in ends if abs(values.get(e, 0.0)) >= 0.05]
        if not found and name != "mother":
            continue
        color = COLORS[kind]
        head = f"url(#sam-{name}-{list(COLORS).index(kind)})"
        out.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
            f'marker-end="{head}"/>'
        )
        label = f"{sum(found):.1f}" if found else words
        labels.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="13" font-weight="600">{label}</text>'
        )
    for box, (x, y, what) in BOXES.items():
        codes = middle if box == "MID" else [box]
        lit = any(a in has for a in codes)
        if box == "MID":
            what = ACCOUNTS[codes[0]] if len(codes) == 1 else "firms or the region"
        width = 780 if box == "COM" else 100 if box in SMALL else 130
        out.append(_box(x, y, width, " or ".join(codes), what, lit))
    out += labels
    x = 10
    for kind, color in COLORS.items():
        out.append(f'<rect x="{x}" y="474" width="12" height="4" fill="{color}"/>')
        out.append(
            f'<text x="{x + 18}" y="481" font-size="12" '
            f'fill="var(--pst-color-text-base)">{kind}</text>'
        )
        x += 50 + 7 * len(kind)
    return "\n".join([*out, "</svg>", ""])


def _slot(account: str, middle: list[str]) -> list[str]:
    return middle if account == "MID" else [account]


def _box(x: int, y: int, width: int, code: str, what: str, lit: bool) -> str:
    look = (
        'fill="var(--pst-color-surface)" stroke="var(--pst-color-text-muted)"'
        if lit
        else 'fill="none" stroke="var(--pst-color-border)" stroke-dasharray="4 4"'
    )
    mid = x + width / 2
    fade = "" if lit else ' opacity="0.45"'
    ink = 'text-anchor="middle" fill="var(--pst-color-text-base)"'
    small = 9.5 if len(what) > 22 else 11
    return (
        f'<g{fade}><rect x="{x}" y="{y}" width="{width}" height="44" rx="6" {look}/>'
        f'<text x="{mid}" y="{y + 19}" {ink} font-size="14" font-weight="700">{code}</text>'
        f'<text x="{mid}" y="{y + 35}" {ink} font-size="{small}">{what}</text></g>'
    )


def drawings() -> dict[Path, str]:
    return {DRAWINGS / f"{n}.svg": drawing(n) for n in ("mother", *MODELS)}


def main() -> int:
    old = {page: page.read_text() for page in PAGES}
    old |= {p: p.read_text() if p.exists() else "" for p in drawings()}
    new = render({page: old[page] for page in PAGES}) | drawings()
    changed = [page for page in new if new[page] != old[page]]
    if "--check" in sys.argv[1:]:
        for page in changed:
            print(f"{page}: old; run scripts/dev/write_sam_guide.py")
        return int(bool(changed))
    for page in changed:
        page.write_text(new[page])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

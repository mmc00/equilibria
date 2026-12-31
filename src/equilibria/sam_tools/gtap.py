"""A region's SAM from a GTAP database, for any model (MAR-410).

The database is the one of GTAP 7 on (``VDFB``, ``MAKB``...) or the classic one, up to
GTAP 10 (``VDFM``, ``TVOM``...), in a HAR file or in a GDX file. Only the names and a few
conventions change; the SAM has the same accounts for both.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from equilibria.babel.gdx.reader import (
    read_gdx,
    read_parameter_values,
    read_set_elements,
)
from equilibria.babel.har.reader import read_har
from equilibria.babel.sam import SAM
from equilibria.sam_tools.checks import unbalanced_accounts

Cells = dict[tuple[str, ...], float]

HOUSEHOLD = ("HHD", "household")
GOVERNMENT = ("GOV", "government")
INVESTMENT = ("INV", "investment")
WORLD = ("ROW", "world")
SALES, IMPORTS, EXPORTS, OUTPUT, INCOME = (
    ("TAX", name) for name in ("sales", "imports", "exports", "output", "income")
)

#: What the SAM reads, by its name in GTAP 7 on: the classic name.
CLASSIC = {
    "vdfp": "vdfa", "vdfb": "vdfm", "vmfp": "vifa", "vmfb": "vifm",
    "vdpp": "vdpa", "vdpb": "vdpm", "vmpp": "vipa", "vmpb": "vipm",
    "vdgp": "vdga", "vdgb": "vdgm", "vmgp": "viga", "vmgb": "vigm",
    "evfb": "vfm", "evfp": "evfa", "vfob": "vxwd", "vxsb": "vxmd",
    "vcif": "viws", "vmsb": "vims", "vst": "vst",
}  # fmt: skip
#: The column of the firms' purchases that is investment in the classic database.
CAPITAL_GOODS = "cgds"
#: The factor that the agro-ecological zones split.
LAND = frozenset({"Land", "land", "LAND"})


class GTAPDatabase:
    """The flows of a GTAP database, in millions of dollars, by region.

    ``classic`` says if it has the names used up to GTAP 10. ``zones`` are the
    agro-ecological zones, if the file splits the land among them; it also has the land as
    one factor. Names are not case-sensitive.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"no GTAP database at {self.path}")
        self._arrays: dict[str, tuple[list[list[str]], np.ndarray]] = {}
        self._cells: dict[str, Cells] = {}
        self.zones: frozenset[str] = frozenset()
        if self.path.suffix.lower() == ".gdx":
            self._gdx = read_gdx(self.path)
            self._names = {s["name"].lower(): s["name"] for s in self._gdx["symbols"]}
            if "aez" in self._names:
                zones = read_set_elements(self._gdx, self._names["aez"])
                self.zones = frozenset(zone for (zone,) in zones)
        else:
            self._gdx = None
            for name, header in read_har(self.path).items():
                values = np.asarray(header.array)
                if values.dtype.kind == "f" and header.set_names:
                    elements = [
                        [str(e).strip() for e in s] for s in header.set_elements
                    ]
                    self._arrays[name.lower()] = (elements, values)
            self._names = {name: name for name in self._arrays}
        self.classic = "vdfb" not in self._names
        need = (
            {"vdfm", "vfm", "vxwd", "viws", "vst"} if self.classic else {"makb", "maks"}
        )
        missing = sorted(need - set(self._names))
        if missing:
            raise ValueError(
                f"{self.path} is not a GTAP database: it has no "
                + ", ".join(name.upper() for name in missing)
            )

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._names

    @property
    def regions(self) -> tuple[str, ...]:
        """The regions, as the file writes them."""
        name = "vst"
        if self._gdx is None:
            return tuple(self._arrays[name][0][-1])
        return tuple(
            sorted({key[-1] for key in self._read("vdpm" if self.classic else "vdpb")})
        )

    def region(self, name: str) -> str:
        """``name`` as the file writes it."""
        found = {r.lower(): r for r in self.regions}.get(name.lower())
        if found is None:
            raise ValueError(
                f"no region {name!r} in {self.path.name}; it has "
                + ", ".join(self.regions)
            )
        return found

    def _read(self, name: str) -> Cells:
        assert self._gdx is not None
        if name not in self._cells:
            self._cells[name] = read_parameter_values(self._gdx, self._names[name])
        return self._cells[name]

    def flow(self, name: str, region: str, axis: int = -1) -> Cells:
        """The cells of ``name`` in ``region``, which is dropped from the key. ``axis``
        is its place in the key: the last one, or 1 for the exporter. A database without
        ``name`` stops here."""
        name = name.lower()
        if name not in self._names:
            raise ValueError(f"{self.path.name} has no {name.upper()}")
        if self._gdx is not None:
            place = axis if axis >= 0 else len(next(iter(self._read(name)), " ")) + axis
            return {
                key[:place] + key[place + 1 :]: value
                for key, value in self._read(name).items()
                if key[place] == region and value
            }
        elements, values = self._arrays[name]
        axis %= len(elements)
        part = np.take(values, elements[axis].index(region), axis=axis)
        rest = elements[:axis] + elements[axis + 1 :]
        return {
            tuple(names[i] for names, i in zip(rest, at, strict=True)): float(
                part[tuple(at)]
            )
            for at in np.argwhere(part)
        }


def _flow(data: GTAPDatabase, name: str, region: str, axis: int = -1) -> Cells:
    return data.flow(CLASSIC[name] if data.classic else name, region, axis)


def _wedge(purchase: Cells, basic: Cells) -> dict[str, float]:
    """The tax by commodity: the value with it less the value without it."""
    tax: dict[str, float] = defaultdict(float)
    for sign, cells in ((1, purchase), (-1, basic)):
        for key, value in cells.items():
            tax[key[0]] += sign * value
    return tax


def _factor_taxes(data: GTAPDatabase, region: str) -> Cells:
    """What the firms pay for a factor less its basic value. The sign of ``FBEP`` changes
    from one database to another, so it is only read when there is no value at
    purchasers' prices (the GDX of the World Bank, where a subsidy is negative)."""
    if (CLASSIC["evfp"] if data.classic else "evfp") in data:
        tax: Cells = defaultdict(float)
        for sign, name in ((1, "evfp"), (-1, "evfb")):
            for key, value in _flow(data, name, region).items():
                tax[key] += sign * value
        return tax
    tax = defaultdict(float)
    for name in ("ftrv", "fbep"):
        for key, value in data.flow(name, region).items():
            tax[key] += value
    return tax


def _output(data: GTAPDatabase, region: str) -> tuple[Cells, dict[str, float]]:
    """The make matrix (activity, commodity) at basic prices and the output taxes."""
    if not data.classic:
        make: Cells = {(a, c): v for (c, a), v in data.flow("makb", region).items()}
        tax: dict[str, float] = defaultdict(float)
        for (a, _), value in make.items():
            tax[a] += value
        for (_, a), value in data.flow("maks", region).items():
            tax[a] -= value
        return make, tax
    subsidies = {a: -v for (a,), v in data.flow("osep", region).items()}
    made = data.flow("tvom", region)
    return {(key[0], key[-1]): value for key, value in made.items()}, subsidies


def sam_from_gtap(
    source: Path | str | GTAPDatabase,
    region: str,
    *,
    land_zones: bool = False,
    warn: bool = True,
) -> SAM:
    """The SAM of ``region`` from a GTAP database, in millions of dollars.

    Args:
        source: The database: a ``basedata.har``, a GDX with the same flows, or a
            :class:`GTAPDatabase`, to read the file once for several regions.
        region: The region, as in the database (upper or lower case).
        land_zones: A factor for each agro-ecological zone in the place of the land, for a
            database that has them (GTAP-AEZ).
        warn: Say which accounts do not balance.

    Returns:
        A SAM whose accounts are a category and a name:

        - ``ACT``, ``COM`` and ``FAC``: the activities, commodities and factors of the
          database. Buyers pay purchasers' prices, and each commodity pays its taxes.
        - ``TAX``: ``sales``, ``imports``, ``exports``, ``output``, ``income``, and
          ``factor NAME`` for each factor. A subsidy is a negative tax.
        - ``HHD``, ``GOV``, ``INV`` and ``ROW``: the household, the government, saving and
          investment, and the rest of the world, which buys the transport margins too.

    The database has one saving for the whole region. Here the household saves what is
    left of the factor income after its tax and its purchases, and the government what is
    left of the taxes; the sum is the saving of the database plus depreciation. No
    transfer between them is made up, so one of the two can be negative.

    Nothing is balanced or dropped. If an account does not balance in the database, a
    warning names it, and the SAM needs a balancing method before a model uses it.

    Example:
        >>> sam = sam_from_gtap("basedata.har", region="CRI")
        >>> sam.get_value("HHD", "household", "FAC", "Capital")
    """
    data = source if isinstance(source, GTAPDatabase) else GTAPDatabase(source)
    region = data.region(region)
    if land_zones and not data.zones:
        raise ValueError(f"{data.path.name} has no agro-ecological zones")
    twice = LAND if land_zones else data.zones
    pays: dict[tuple[tuple[str, str], tuple[str, str]], float] = defaultdict(float)

    def flow(name: str, axis: int = -1) -> Cells:
        return _flow(data, name, region, axis)

    make, output_tax = _output(data, region)
    for (a, c), value in make.items():
        pays[("ACT", a), ("COM", c)] += value
    for a, value in output_tax.items():
        pays[OUTPUT, ("ACT", a)] += value

    # purchases at purchasers' prices, and the taxes in them
    buyers = {"f": None, "p": HOUSEHOLD, "g": GOVERNMENT}
    if not data.classic:
        buyers["i"] = INVESTMENT
    for origin in "dm":
        for letter, buyer in buyers.items():
            bought = flow(f"v{origin}{letter}p")
            for key, value in bought.items():
                who = buyer or (
                    INVESTMENT
                    if data.classic and key[1].lower() == CAPITAL_GOODS
                    else ("ACT", key[1])
                )
                pays[("COM", key[0]), who] += value
            for c, value in _wedge(bought, flow(f"v{origin}{letter}b")).items():
                pays[SALES, ("COM", c)] += value

    # trade: a classic GDX leaves out the value with the tax when there is no tax
    for name, taxed, axis, tax in (
        ("vcif", "vmsb", -1, IMPORTS),
        ("vfob", "vxsb", 1, EXPORTS),
    ):
        border, inside = flow(name, axis), flow(taxed, axis)
        for key, value in border.items():
            com = ("COM", key[0])
            pays[(WORLD, com) if tax is IMPORTS else (com, WORLD)] += value
            gap = inside.get(key, value) - value
            pays[tax, com] += gap if tax is IMPORTS else -gap
    for (c,), value in flow("vst").items():
        pays[("COM", c), WORLD] += value

    # factors: the household gets their basic value and pays the income tax
    for (f, a), value in flow("evfb").items():
        if f in twice:
            continue
        pays[("FAC", f), ("ACT", a)] += value
        pays[HOUSEHOLD, ("FAC", f)] += value
        pays[INCOME, HOUSEHOLD] += value
    for key, value in data.flow("evoa" if data.classic else "evos", region).items():
        if key[0] not in data.zones:
            pays[INCOME, HOUSEHOLD] -= value
    for (f, a), value in _factor_taxes(data, region).items():
        if f in twice:
            continue
        pays[("TAX", f"factor {f}"), ("ACT", a)] += value

    # the government gets the taxes; what is not spent is saved
    for (receiver, _), value in list(pays.items()):
        if receiver[0] == "TAX":
            pays[GOVERNMENT, receiver] += value
    for account in (HOUSEHOLD, GOVERNMENT, WORLD):
        received = sum(v for (row, _), v in pays.items() if row == account)
        paid = sum(v for (_, col), v in pays.items() if col == account)
        pays[INVESTMENT, account] = received - paid
    return _table(pays, f"{region} from {data.path.name}", warn)


def _table(pays: dict, name: str, warn: bool) -> SAM:
    kinds = ("ACT", "COM", "FAC", "TAX", "HHD", "GOV", "INV", "ROW")
    accounts = dict.fromkeys(a for pair, value in pays.items() if value for a in pair)
    order = sorted(accounts, key=lambda account: kinds.index(account[0]))
    index = pd.MultiIndex.from_tuples(order)
    place = {account: i for i, account in enumerate(order)}
    matrix = np.zeros((len(order), len(order)))
    for (row, col), value in pays.items():
        if value:
            matrix[place[row], place[col]] = value
    table = pd.DataFrame(matrix, index=index, columns=index)
    problems = unbalanced_accounts(table) if warn else []
    if problems:
        warnings.warn(
            f"the SAM of {name} does not balance, because the database does not:\n  - "
            + "\n  - ".join(problems),
            stacklevel=3,
        )
    return SAM.from_dataframe(table, name=name)

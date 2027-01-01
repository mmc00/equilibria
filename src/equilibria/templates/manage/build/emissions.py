"""Emissions of the base year by buyer (``inc/cal/iniEmis.inc``).

GTAP gives the emissions of each activity by what it burns, its land and capital, and its
output. They are first moved to the national inventory of the country (CAIT: agriculture,
transport, buildings...), with the smallest change of the shares each GTAP cell has in the
inventories, and then to the accounts of the SAM.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.templates.manage.build.tables import Table, table

GASES = ("co2", "n2o", "ch4", "f-Gas")
HOUSEHOLDS, GOVERNMENT = "h0", "gov0"  # buyers that are no activity
LAND, CAPITAL, OUTPUT = "lnd0", "cap0", "emixp"  # sources that are no product
INVENTORIES = (
    "agri", "Trans", "ElecHeat", "Build", "ManuCons", "Fugi", "Indu", "Waste", "LULUCF",
)  # fmt: skip
CROPS = ("pdr", "wht", "gro", "v_f", "osd", "c_b", "pfb", "ocr")
ANIMALS = ("oap", "ctl", "rmk", "wol")
MANUFACTURES = (
    "coa", "oil", "gas", "omn", "cmt", "omt", "vol", "mil", "pcr", "sgr", "ofd", "b_t",
    "tex", "wap", "lea", "lum", "ppp", "p_c", "crp", "nmm", "i_s", "nfm", "fmp", "ele",
    "ome", "mvh", "otn", "omf", "ely", "gdt", "wtr", "cns",
)  # fmt: skip
ELECTRICITY = ("ely",)
# Tonnes of carbon dioxide one tonne of a gas is worth. The file of MANAGE-WB has the tonnes of
# each gas (GTAP's NC_QO, NC_ENDW, NC_TRAD and NC_HH, in Gg) under the names of GTAP's
# parameters in CO2 equivalent, and its program takes them as such. These are the factors
# between the two in GTAP's file (CONSLD_2011.har); for the fluorinated gases, a mix, the
# mean of the world in the sectors that emit them.
WARMING = {"ch4": 21.0, "n2o": 310.0}
WARMING_FLUORINATED = {"crp": 3457.9, "nfm": 7400.1, "ele": 1734.8, "ely": 23900.0}
_FUGITIVE = ("coa", "gas", "oil", "gdt", "p_c")
_FOSSIL = ("coa", "oil", "gas")
#: The sectors that may take the inventory of waste: public services, where GTAP 9 has the
#: methane of landfills, or water, all of whose emissions MANAGE-WB takes as waste.
WASTE_SECTORS = ("osg", "wtr")
_PENALTY = 10.0  # of the shares of a cell not adding to 1

Cell = tuple[str, str, str]  # gas, source, buyer: GTAP codes in lower case


@dataclass(frozen=True)
class Emissions:
    """The emissions of a country in the accounts of the model (Mt of CO2 equivalent)."""

    bought: Table = field(default_factory=Table)  # (gas, good or factor, buyer)
    output: Table = field(default_factory=Table)  # (gas, activity)
    shares: Table = field(default_factory=Table)  # (inventory, gas, source, buyer)
    energy: Table = field(default_factory=Table)  # (good, buyer), Mtoe
    has_inventory: bool = False


def read_emissions(path: Path, region: str) -> tuple[dict[Cell, float], Table]:
    """The emissions of ``region`` and its use of energy, in GTAP's codes."""
    data = read_gdx(path)

    def of(name: str) -> dict[tuple[str, ...], float]:
        return {
            tuple(k.lower() for k in key[:-1]): value
            for key, value in read_parameter_values(data, name).items()
            if key[-1].lower() == region.lower()
        }

    out: dict[Cell, float] = defaultdict(float)
    for (gas, good, buyer), value in of("nc_trad_ceq").items():
        out[gas, good, buyer] += value
    for (gas, good), value in of("nc_hh_ceq").items():
        out[gas, good, HOUSEHOLDS] += value
    for (gas, activity), value in of("nc_qo_ceq").items():
        kept = gas if gas in ("co2", "ch4", "n2o") else "f-gas"
        out[kept, OUTPUT, activity] += value
    for (gas, factor, activity), value in of("nc_endw_ceq").items():
        if factor in ("land", "capital"):
            out[gas, LAND if factor == "land" else CAPITAL, activity] += value
    for cell in out:
        gas, _, buyer = cell
        out[cell] *= (
            WARMING_FLUORINATED[buyer] if gas == "f-gas" else WARMING.get(gas, 1.0)
        )
    # carbon dioxide comes from the fuels only
    out = defaultdict(float, {k: v for k, v in out.items() if k[0] != "co2" or k[1] in (OUTPUT, LAND, CAPITAL)})  # fmt: skip
    for domestic, imported in (("mdf", "mif"), ("mdg", "mig"), ("mdp", "mip")):
        for name in (domestic, imported):
            buyer = {"g": GOVERNMENT, "p": HOUSEHOLDS}.get(name[-1])
            for key, value in of(name).items():
                out["co2", key[0], buyer or key[1]] += value
    energy = Table()
    for name in ("edf", "eif", "edp", "eip"):
        for key, value in of(name).items():
            cell = (key[0], HOUSEHOLDS if name[-1] == "p" else key[1])
            energy[cell] += value
    return {k: v for k, v in out.items() if v}, energy


def read_inventory(path: Path, region: str, year: int) -> dict[tuple[str, str], float]:
    """The inventory of ``region`` by (inventory, gas) in the years nearest to ``year``."""
    cells = read_parameter_values(read_gdx(path), "p_ghgInv")
    years = {int(key[4]) for key in cells}
    nearest = min(abs(y - year) for y in years)
    kept = [str(y) for y in years if abs(y - year) == nearest]
    names: dict[str, str] = {n.lower(): n for n in INVENTORIES}
    out: dict[tuple[str, str], float] = defaultdict(float)
    for (source, where, inventory, gas, when), value in cells.items():
        if source == "CAIT" and where.lower() == region.lower() and when in kept:
            out[names[inventory.lower()], gas.lower()] += value / len(kept)
    return dict(out)


def _wanted(gas: str, source: str, buyer: str, waste: str) -> dict[str, float]:
    """The share of a GTAP cell in each inventory, before it is scaled to 1. The rules
    of the program in its order: a later one replaces an earlier one. With ``waste`` not
    ``"wtr"`` the last one is ours."""
    out: dict[str, float] = {}
    farm = buyer in CROPS or buyer in ANIMALS
    activity = buyer not in (HOUSEHOLDS, GOVERNMENT)
    final = not activity
    factory, power = buyer in MANUFACTURES, buyer in ELECTRICITY
    process = source in (LAND, CAPITAL, OUTPUT)
    energy = source in (*_FOSSIL, "gdt")

    if buyer == waste == "wtr":
        out["Waste"] = 1.0
    if farm and process:
        out["agri"] = 1.0
    if farm and gas == "co2":
        out["agri"] = 0.10
    if (farm and source == "crp") or source == "frs":
        out["LULUCF"] = 1.0
    if farm and source == LAND:
        out["LULUCF"] = 0.01
    if source == OUTPUT and activity:
        if gas != "co2" and buyer not in _FUGITIVE and not farm and buyer != "wtr":
            out["Indu"] = 1.0
        if gas == "co2" and buyer == "nmm":
            out["Indu"] = 1.0
    if source == "crp" and not farm:
        out["Indu"] = 1.0
    if buyer in ("atp", "wtp", "otp"):
        out["Trans"] = 1.0
    if source == "p_c":
        out["Trans"] = 0.25 if factory else 0.5
    if source == "gdt" and final:
        out["Trans"] = 0.01
    if final and source == "p_c":
        out["Build"] = 0.50
    if final and source == "gdt":
        out["Build"] = 0.99
    if activity and energy:
        out["Build"] = 0.9
        if farm:
            out["Build"] = 0.1
        if factory:
            out["Build"] = 0.05
        if power:
            out["Build"] = 0.0
    if final and source in _FOSSIL:
        out["Build"] = 1.0
    if power:
        out["ElecHeat"] = 1.0
    if factory:
        out["ManuCons"] = 0.93
    if process and buyer in _FUGITIVE:
        out["Fugi"] = 0.99
        out["ManuCons"] = 0.0
    if power:
        out["ManuCons"] = out["Fugi"] = 0.0
    if waste != "wtr" and gas != "co2" and source == OUTPUT and buyer in (waste, "wtr"):
        out = {"Waste": 1.0}
    return {k: v for k, v in out.items() if v}


def allocate(
    emissions: Mapping[Cell, float],
    inventory: Mapping[tuple[str, str], float],
    waste: str = WASTE_SECTORS[0],
) -> dict[tuple[str, Cell], float]:
    """The share of each GTAP cell in each inventory, so that the inventories are the ones
    of the country: the least squares of the relative changes of the shares, plus a
    penalty when those of a cell do not add to 1. Land use of carbon dioxide, which may be
    a sink, is not matched."""
    out: dict[tuple[str, Cell], float] = {}
    for gas in dict.fromkeys(cell[0] for cell in emissions):
        known = {i for (i, g), v in inventory.items() if g == gas and v}
        cells = [cell for cell in emissions if cell[0] == gas]
        pairs: list[tuple[str, Cell]] = []
        start: list[float] = []
        for cell in cells:
            wanted = _wanted(*cell, waste)
            if known and not wanted:
                raise ValueError(f"no inventory takes the emissions {cell}")
            wanted = {i: v for i, v in wanted.items() if i in known}
            total = sum(wanted.values())
            for i, value in wanted.items():
                pairs.append((i, cell))
                start.append(value / total)
        if not pairs:
            continue
        begin = np.array(start)
        size = np.array([emissions[cell] for _, cell in pairs])
        where = {cell: k for k, cell in enumerate(cells)}
        adds = np.zeros((len(cells), len(pairs)))
        adds[[where[cell] for _, cell in pairs], range(len(pairs))] = 1.0
        rows, targets = [], []
        for i in dict.fromkeys(i for i, _ in pairs):
            if (i, gas) != ("LULUCF", "co2"):
                inside = np.array([name == i for name, _ in pairs])
                rows.append(np.where(inside, size, 0.0) / inventory[i, gas])
                targets.append(1.0)
        # the unknown is the share over its start
        bent = adds * begin
        hessian = np.eye(len(pairs)) + _PENALTY * bent.T @ bent
        slope = np.ones(len(pairs)) + _PENALTY * bent.T @ np.ones(len(cells))
        found = _least_squares(
            hessian, slope, np.array(rows).reshape(-1, len(pairs)) * begin, np.array(targets), gas
        )  # fmt: skip
        out |= dict(zip(pairs, found * begin, strict=True))
    return out


def _least_squares(
    hessian: np.ndarray,
    slope: np.ndarray,
    rows: np.ndarray,
    right: np.ndarray,
    gas: str,
) -> np.ndarray:
    """``min x'Hx/2 - s'x`` with ``rows x = right`` and ``x >= 0``, by active sets. A
    column is in one row at most, so all of a row at the same level is a first guess."""
    n = len(slope)
    x = np.ones(n)
    for row, value in zip(rows, right, strict=True):
        x[row != 0] = value / row.sum()
    zero = np.zeros(n, dtype=bool)
    for _ in range(20 * n):
        free = np.flatnonzero(~zero)
        inside = rows[:, free]
        solved = np.linalg.solve(
            hessian[np.ix_(free, free)], np.column_stack([slope[free], inside.T])
        )
        prices = np.linalg.solve(inside @ solved[:, 1:], inside @ solved[:, 0] - right)
        aim = np.zeros(n)
        aim[free] = solved[:, 0] - solved[:, 1:] @ prices
        down = np.flatnonzero(~zero & (aim < 0))
        if len(down):
            steps = x[down] / (x[down] - aim[down])
            step = min(steps.tolist())
            x += step * (aim - x)
            hit = down[steps <= step]
            x[hit], zero[hit] = 0.0, True
            continue
        x = aim
        pull = np.where(zero, hessian @ x - slope + rows.T @ prices, 0.0)
        if min(pull.tolist()) > -1e-10:
            return x
        zero[np.argmin(pull)] = False
    raise ValueError(f"the inventory of {gas} cannot be matched with GTAP's emissions")


def country_emissions(
    gtap: Path,
    inventories: Path,
    region: str,
    sam: Table,
    accounts: Mapping[str, Iterable[str]],
    activities: Mapping[str, tuple[str, ...]],
    products: Mapping[str, tuple[str, ...]],
    year: int = 2014,
    waste: str = WASTE_SECTORS[0],
) -> Emissions:
    """The emissions of ``region`` over the cells of ``sam`` (receiver, payer).

    ``accounts`` has the members of ``a``, ``i``, ``h``, ``gov``, ``lnd`` and ``cap``;
    ``activities`` and ``products`` the accounts of each GTAP code; ``waste`` is the
    sector of ``WASTE_SECTORS`` that takes the inventory of waste."""
    if waste not in WASTE_SECTORS:
        raise ValueError(f"waste = {waste!r}: one of {WASTE_SECTORS} expected")
    raw, burnt = read_emissions(gtap, region)
    of = {name: tuple(members) for name, members in accounts.items()}
    sources = {**products, LAND: of["lnd"], CAPITAL: of["cap"]}
    buyers = {**activities, HOUSEHOLDS: of["h"], GOVERNMENT: of["gov"]}
    spent: dict[str, float] = defaultdict(float)
    for (_, payer), value in sam.items():
        spent[payer] += value

    def flows(source: str, buyer: str) -> list[tuple[str, str, float]]:
        return [
            (row, col, sam[row, col])
            for row in sources.get(source, ())
            for col in buyers.get(buyer, ())
        ]

    raw = {
        cell: value
        for cell, value in raw.items()
        if (
            sum(spent[account] for account in activities.get(cell[2], ()))
            if cell[1] == OUTPUT
            else sum(v for *_, v in flows(*cell[1:]))
        )
    }
    inventory = read_inventory(inventories, region, year)
    # an inventory with no emission of GTAP to fill it is left out
    reached = {(i, cell[0]) for cell in raw for i in _wanted(*cell, waste)}
    inventory = {k: v for k, v in inventory.items() if v and k in reached}
    split = allocate(raw, inventory, waste)
    if inventory:
        gases = {gas for _, gas in inventory}
        scale: dict[Cell, float] = defaultdict(float)
        for (_, cell), value in split.items():
            scale[cell] += value
        raw = {
            cell: value * scale[cell] if cell[0] in gases else value
            for cell, value in raw.items()
        }
        split = {(i, c): v / scale[c] for (i, c), v in split.items() if v}

    gas_label = {g.lower(): g for g in GASES}
    bought, output = Table(), Table()
    parts: dict[tuple[str, ...], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    whole: dict[tuple[str, ...], float] = defaultdict(float)
    by_cell: dict[Cell, list[tuple[str, float]]] = defaultdict(list)
    for (i, cell), value in split.items():
        by_cell[cell].append((i, value))
    for cell, value in raw.items():
        gas, source, buyer = cell
        name = gas_label.get(gas, gas)
        if source == OUTPUT:
            into = {(name, "EmiXP", a): spent[a] for a in activities.get(buyer, ())}
        else:
            into = {(name, row, col): v for row, col, v in flows(source, buyer)}
        total = sum(into.values())
        for key, flow in into.items():
            if not flow:
                continue
            if source == OUTPUT:
                output[name, key[2]] += value * flow / total
            else:
                bought[key] += value * flow / total
            whole[key] += value
            for i, part in by_cell[cell]:
                parts[key][i] += part * value
    shares = table(
        ((i, *key), v / whole[key]) for key, of_i in parts.items() for i, v in of_i.items()
    )  # fmt: skip
    # the shares again on the inventory, which a good in several GTAP codes may miss
    reached_now: dict[tuple[str, str], float] = defaultdict(float)
    for (i, gas, source, buyer), v in shares.items():
        flow = output[gas, buyer] if source == "EmiXP" else bought[gas, source, buyer]
        reached_now[i, gas] += v * flow
    for key in shares:
        target = inventory.get((key[0], key[1].lower()), 0.0)
        shares[key] *= target / reached_now[key[0], key[1]]

    energy = Table()
    for (good, buyer), value in burnt.items():
        if buyer != GOVERNMENT:
            into = flows(good, buyer)
            total = sum(v for *_, v in into)
            for row, col, v in into:
                if v:
                    energy[row, col] += value * v / total
    return Emissions(table(bought), table(output), shares, table(energy), bool(inventory))  # fmt: skip

"""ALTERTAX closure on the family route: the table, the exp parser and the closure.

``templates/gtap/gempack_instruments.yaml`` maps every exogenous name of GEMPACK's
``altax.exp`` (plus the numeraire) to its equilibria counterpart; ``altertax_closure`` is the config that table
decides. No Pyomo here.
"""

from __future__ import annotations

import re
from pathlib import Path

from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
from equilibria.templates.gtap.instrument_names import load_rows

# nus333 has two regions (USA, ROW). In altax.exp del_tbal("USA") is exogenous (USA's
# savf fixed under capFix) and cgdslack("ROW") is exogenous: ROW is the region whose
# balance is left free, so ROW is the residual region of the capital account.
# The closure carries no residual region: Task 2 passes it explicitly, as
# ``GTAP(params, altertax_closure(), residual_region=ALTAX_RESIDUAL_REGION, ...)``.
ALTAX_RESIDUAL_REGION = "ROW"


def load_closure_map() -> list[dict]:
    """The rows of ``gempack_instruments.yaml``: ``gempack``, ``equilibria``, ``kind``,
    ``reason`` (and ``dims``/``index`` on the shockable ones)."""
    return load_rows()


def parse_exp_exogenous(exp_path: Path) -> list[str]:
    """Names in the ``Exogenous`` block of a GEMPACK ``.exp`` (to the closing ``;``), with
    their quoted element when there is one, e.g. ``del_tbal("USA")``. ``!`` starts a
    comment."""
    text = "\n".join(
        line.split("!", 1)[0] for line in Path(exp_path).read_text().splitlines()
    )
    m = re.search(r"(?im)^\s*exogenous\b(.*?);", text, re.S)
    if m is None:
        raise ValueError(f"{exp_path}: no Exogenous block")
    names: list[str] = []
    for tok in m.group(1).split():
        if tok not in names:
            names.append(tok)
    return names


def residual_region_from_exp(path: Path) -> str:
    """The residual region of a GEMPACK closure (``.exp`` or ``.cmf``): the element of
    its one exogenous ``cgdslack("<region>")``. nus333's ``altax.exp`` gives ``ROW``,
    the RunGTAP ``run.cmf`` of 9x10 ``RestofWorld``."""
    found = [
        m.group(1)
        for name in parse_exp_exogenous(path)
        if (m := re.fullmatch(r'cgdslack\("([^"]+)"\)', name, re.I))
    ]
    if len(found) != 1:
        raise ValueError(
            f'{path}: expected one exogenous cgdslack("<region>"), found {found}'
        )
    return found[0]


def altertax_closure() -> GTAPClosureConfig:
    """The route's closure (``_solve_shock``'s) under the name ``altertax_gempack``:
    ``prep_square`` refuses the name ``altertax`` (Malcolm's closure). Taxes, technology
    and endowments are ShockBlock instruments (fixed per period), not closure flags.
    The residual region is not a field here: pass ``ALTAX_RESIDUAL_REGION`` explicitly.
    ``unit_sigma="gempack"``: the elasticities ``altertax.prm`` sets to 1 are exact
    Cobb-Douglas nests, not the 1.01 stand-in."""
    return GTAPClosureConfig(
        name="altertax_gempack",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=True,
        savf_flag="capFix",
        numeraire="pnum",
        va_subsidy_basis="gempack",
        unit_sigma="gempack",
    )

"""What a GTAP 6 base must satisfy before it is calibrated (MAR-330); GTAPCOUR reads the
same headers and adds its own (``templates.gtapcour.data``).

``basedata.har`` of GTAP 6 has no value of output: gtap.tab adds the sales up and calls
the distance to the costs an output tax. So costs and sales are not two numbers that can
disagree, and a flow that is wrong only on one side of a tax (VDFA, VDPM, EVFA, VXMD...)
loads as another tax rate. What can disagree is what is here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from equilibria.babel.har.checks import gaps, read_checked, stop

if TYPE_CHECKING:
    from equilibria.babel.har.symbols import HeaderArray

#: The value headers of gtap.tab and their sets.
FLOWS = {
    "SAVE": "REG", "VDEP": "REG", "VKB": "REG", "DPSM": "REG",
    "VDGA": "TRAD REG", "VDGM": "TRAD REG", "VIGA": "TRAD REG", "VIGM": "TRAD REG",
    "VDPA": "TRAD REG", "VDPM": "TRAD REG", "VIPA": "TRAD REG", "VIPM": "TRAD REG",
    "VDFA": "TRAD PROD REG", "VDFM": "TRAD PROD REG",
    "VIFA": "TRAD PROD REG", "VIFM": "TRAD PROD REG",
    "EVFA": "ENDW PROD REG", "VFM": "ENDW PROD REG", "EVOA": "ENDW REG",
    "VXMD": "TRAD REG REG", "VXWD": "TRAD REG REG",
    "VIWS": "TRAD REG REG", "VIMS": "TRAD REG REG",
    "VTWR": "MARG TRAD REG REG", "VST": "MARG REG",
}  # fmt: skip
#: A region may dissave.
MAY_BE_NEGATIVE = frozenset({"SAVE"})

ELASTICITIES = {
    "ESBD": "TRAD", "ESBM": "TRAD", "INCP": "TRAD REG", "SUBP": "TRAD REG",
    "ESBT": "PROD", "ESBV": "PROD", "ETRE": "ENDW", "RFLX": "REG",
}  # fmt: skip
#: The transformation elasticity is written negative; a CDE parameter may be.
ELASTICITIES_MAY_BE_NEGATIVE = frozenset({"ETRE", "SUBP"})


def check_basedata(
    headers: Mapping[str, HeaderArray],
    members: Mapping[str, Sequence[str]],
    path: Path,
) -> None:
    """The flows are all there, for the sets of the base, have their sign, and balance."""
    v = read_checked(headers, members, path, FLOWS, {}, MAY_BE_NEGATIVE)
    trad, reg, marg = (members[s] for s in ("TRAD", "REG", "MARG"))
    investment = (v["VDFA"] + v["VIFA"])[:, -1].sum(0)  # CGDS, the last of PROD
    problems = [
        *gaps(
            "imports of a good (VIMS) and their uses (VIFM, VIPM, VIGM)",
            v["VIMS"].sum(1),
            v["VIFM"].sum(1) + v["VIPM"] + v["VIGM"],
            trad, reg,
        ),
        *gaps(
            "cif value of a trade flow (VIWS) and its fob value plus margins (VXWD + VTWR)",
            v["VIWS"],
            v["VXWD"] + v["VTWR"].sum(0),
            trad, reg, reg,
        ),
        *gaps(
            "transport margins supplied (VST) and used (VTWR)",
            v["VST"].sum(1),
            v["VTWR"].sum((1, 2, 3)),
            marg,
        ),
        *gaps(
            "saving, depreciation and imports of a region (SAVE + VDEP + VIWS) and its "
            "investment and exports (CGDS of VDFA and VIFA + VXWD + VST)",
            v["SAVE"] + v["VDEP"] + v["VIWS"].sum((0, 1)),
            investment + v["VXWD"].sum((0, 2)) + v["VST"].sum(0),
            reg,
        ),
    ]  # fmt: skip
    stop(path, problems)


def check_elasticities(
    headers: Mapping[str, HeaderArray],
    members: Mapping[str, Sequence[str]],
    path: Path,
) -> None:
    """The parameters are all there, for the sets of the base, and have their sign."""
    read_checked(headers, members, path, ELASTICITIES, {}, ELASTICITIES_MAY_BE_NEGATIVE)
    slug = headers.get("SLUG")
    problems = [f"no header {h}" for h in ("SLUG", "RDLT") if h not in headers]
    if slug is not None and np.size(slug.array) != len(members["ENDW"]):
        problems.append(
            f"SLUG: its size is {slug.array.shape}, not ({len(members['ENDW'])},) (ENDW)"
        )
    stop(path, problems)

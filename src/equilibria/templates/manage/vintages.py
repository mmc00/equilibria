"""Old and new capital (GAMS's ``vintages on``, ``ifVint = 1``).

GAMS gives the production tree a last index ``v``: ``old = v = {""}`` when all the
capital of the country moves freely between activities (putty-putty), ``{Old, New}``
when the capital an activity had last year stays there and only the new one moves
(putty-clay). Python writes the first case without the index (``calibration``). The
second one is the same model plus a second tree, whose variables have the name of the
first with ``New``: ``xfac(n, a)`` is GAMS's ``xfac(n, a, "Old")`` and ``xfacNew(n, a)``
is ``xfac(n, a, "New")``.

``split`` renames the cells of a GAMS run that way, so the rest of the template reads
the two cases alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

NEW = "New"
#: The symbols GAMS indexes by the vintage (lower case) and the place of the index.
VINTAGE_AT = {
    "xfac": 2, "pxfac": 2, "pxfacind": 2, "lambdaxfac": 2, "pxfac_pretax": 2,
    "chixfacv": 0, "p_alphaxfac": 3, "p_sigmaxfac": 2, "flagxfac": 2,
}  # fmt: skip


def has_vintages(params: Mapping[str, Mapping]) -> bool:
    """``ifVint`` of a run's parameters."""
    cells = next((v for k, v in params.items() if k.lower() == "ifvint"), {})
    return cells.get((), 0.0) != 0


def split_key(name: str, key: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """The symbol and the key, with the vintage ``""``, of GAMS's cell ``name(key)``."""
    at = VINTAGE_AT.get(name.lower())
    if at is None or key[at] == "":
        return name, key
    vintage = key[at].lower()
    if vintage not in ("old", "new"):
        raise ValueError(f"{name}{key}: vintage {key[at]!r}, Old or New expected")
    return (name + NEW if vintage == "new" else name), (*key[:at], "", *key[at + 1 :])


def split(symbols: Mapping[str, Mapping[tuple[str, ...], float]]) -> dict[str, dict]:
    """``{symbol: {key: value}}`` with GAMS's cells of the new vintage under their own
    symbol; a symbol with no vintage is copied."""
    out: dict[str, dict] = {}
    for name, cells in symbols.items():
        if name.lower() not in VINTAGE_AT:
            out[name] = dict(cells)
            continue
        for key, value in cells.items():
            symbol, at = split_key(name, key)
            out.setdefault(symbol, {})[at] = value
        out.setdefault(name, {})
    return out


def split_sets(sets: Mapping[str, tuple[tuple[str, ...], ...]]) -> dict[str, Any]:
    """The sets of a run as if it had one vintage: the two trees have the same nodes,
    which is checked."""
    out = dict(sets)
    by_lower = {k.lower(): k for k in sets}
    if not out.get(by_lower.get("new", "new")):
        return out
    flag = by_lower["flagxfac"]
    both = split({flag: dict.fromkeys(sets[flag], 1.0)})
    if set(both[flag]) != set(both[flag + NEW]):
        raise NotImplementedError("flagXfac: the two vintages have different nodes")
    out[flag] = tuple(both[flag])
    out[by_lower["v"]] = out[by_lower["old"]] = (("",),)
    out[by_lower["new"]] = ()
    return out

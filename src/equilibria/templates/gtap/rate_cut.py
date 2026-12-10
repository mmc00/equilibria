"""``rate_cut``: RunGTAP's ``Shock tms = rate% X`` written out as ``tms`` cells.

RunGTAP's ``rate%`` changes the tariff RATE by X %; GEMPACK shocks the POWER
``1 + t``, so each cell gets 100 [(1 + (1 + X/100) t) / (1 + t) - 1], with
t = VMSB/VCIF - 1 from the data (the rule ``data/gtapcour_shocks/tools/make_cmf.py``
checks against RunGTAP's ``tms.shk``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from equilibria.templates.gtap.gtap_parameters import GTAPParameters


def rate_cut(
    params: GTAPParameters,
    pairs: Iterable[tuple[str, str]],
    pct: float,
    commodities: Iterable[str] | None = None,
) -> dict[tuple[str, str, str], float]:
    """The GEMPACK ``tms`` cells ``(commodity, exporter, importer)`` of a ``pct`` %
    change of the tariff rate on every ``(exporter, importer)`` pair of ``pairs``, for
    ``commodities`` (all by default). A route with no trade (VCIF = 0) or no tariff
    (VMSB = VCIF) is left out: its power would not move. Labels take any case; an
    unknown one is a ``ValueError`` that names it. Use the result as
    ``shock({"tms": rate_cut(...)}, params, closure)``; cuts of different size go in
    one dict (``{**rate_cut(...), **rate_cut(...)}``)."""
    regions = _spelling(params.sets.r)
    comms = _spelling(params.sets.i)
    chosen = (
        list(comms.values())
        if commodities is None
        else [_member(c, comms, "COMM") for c in commodities]
    )
    vmsb, vcif = params.benchmark.vmsb, params.benchmark.vcif
    out: dict[tuple[str, str, str], float] = {}
    for s, d in pairs:
        s, d = _member(s, regions, "REG"), _member(d, regions, "REG")
        for i in chosen:
            cif = vcif.get((s, i, d), 0.0)
            if cif <= 0.0:
                continue
            t = vmsb.get((s, i, d), 0.0) / cif - 1.0
            if t == 0.0:
                continue
            out[(i, s, d)] = 100.0 * ((1.0 + (1.0 + pct / 100.0) * t) / (1.0 + t) - 1.0)
    return out


def _spelling(members: Sequence[str]) -> dict[str, str]:
    return {m.lower(): m for m in members}


def _member(label: str, members: dict[str, str], set_name: str) -> str:
    if label.lower() not in members:
        raise ValueError(
            f"rate_cut: {label!r} is not in {set_name} {list(members.values())}"
        )
    return members[label.lower()]

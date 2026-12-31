"""The levels of a GTAP solution read from a GAMS GDX, as a warm start for PATH.

``EQUILIBRIA_GTAP_WARM_START=1`` starts a PATH solve of the 9x10 data at the recorded
GAMS solution (``solver.path_capi``); ``GTAPSolver.apply_solution_hint`` writes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from equilibria.babel.gdx.reader import (
    read_gdx,
    read_parameter_values,
    read_variable_values,
)
from equilibria.templates.gtap.gtap_sets import GTAPSets


def _normalize_singleton_keys(values: dict[Any, float]) -> dict[tuple[str], float]:
    """Normalize 1D variable keys to one-element tuple form.

    This avoids mixed key shapes (e.g. ``"c_Food"`` vs ``("c_Food",)``)
    when comparing snapshots built from different backends.
    """
    normalized: dict[tuple[str], float] = {}
    for key, value in values.items():
        if isinstance(key, tuple):
            if len(key) == 1:
                normalized[(str(key[0]),)] = float(value)
            else:
                continue
        else:
            normalized[(str(key),)] = float(value)
    return normalized


def standard_gtap_reference_gdx() -> Path | None:
    """The recorded GAMS reference of the GTAP Standard 7 distribution's 9x10.

    comp.gms on 9x10 (MCP, ifSUB=1, official getData: fbep = 0), solved on NEOS
    and recorded under data/gtap7/9x10/. None outside a checkout with data/.
    """
    from equilibria.sources import find_reference

    folder = find_reference(
        "9x10", "gams", form="mcp", mode="gtap", ifsub=1, fbep="zero"
    )
    return None if folder is None else folder / "out.gdx"


@dataclass(frozen=True)
class GTAPVariableSnapshot:
    """Snapshot of GTAP variable values."""

    xp: dict[tuple[str, str], float] = field(default_factory=dict)
    x: dict[tuple[str, str, str], float] = field(default_factory=dict)

    xs: dict[tuple[str, str], float] = field(default_factory=dict)
    xds: dict[tuple[str, str], float] = field(default_factory=dict)
    xd: dict[tuple[str, str, str], float] = field(default_factory=dict)

    px: dict[tuple[str, str], float] = field(default_factory=dict)
    pp: dict[tuple[str, str], float] = field(default_factory=dict)
    ps: dict[tuple[str, str], float] = field(default_factory=dict)
    pd: dict[tuple[str, str], float] = field(default_factory=dict)
    pa: dict[tuple[str, str], float] = field(default_factory=dict)
    paa: dict[tuple[str, str, str], float] = field(default_factory=dict)
    pdp: dict[tuple[str, str, str], float] = field(default_factory=dict)

    pmt: dict[tuple[str, str], float] = field(default_factory=dict)
    pmcif: dict[tuple[str, str, str], float] = field(default_factory=dict)

    pet: dict[tuple[str, str], float] = field(default_factory=dict)
    pe: dict[tuple[str, str, str], float] = field(default_factory=dict)
    pefob: dict[tuple[str, str, str], float] = field(default_factory=dict)

    xe: dict[tuple[str, str, str], float] = field(default_factory=dict)
    xw: dict[tuple[str, str, str], float] = field(default_factory=dict)
    xmt: dict[tuple[str, str], float] = field(default_factory=dict)
    xet: dict[tuple[str, str], float] = field(default_factory=dict)
    xaa: dict[tuple[str, str, str], float] = field(default_factory=dict)
    xma: dict[tuple[str, str, str], float] = field(default_factory=dict)

    xwmg: dict[tuple[str, str, str], float] = field(default_factory=dict)
    xmgm: dict[tuple[str, str, str, str], float] = field(default_factory=dict)
    pwmg: dict[tuple[str, str, str], float] = field(default_factory=dict)
    xtmg: dict[tuple[str], float] = field(default_factory=dict)
    ptmg: dict[tuple[str], float] = field(default_factory=dict)

    xf: dict[tuple[str, str, str], float] = field(default_factory=dict)
    xft: dict[tuple[str, str], float] = field(default_factory=dict)
    pf: dict[tuple[str, str, str], float] = field(default_factory=dict)
    pfa: dict[tuple[str, str, str], float] = field(default_factory=dict)
    pft: dict[tuple[str, str], float] = field(default_factory=dict)
    pfact: dict[str, float] = field(default_factory=dict)

    xc: dict[tuple[str, str], float] = field(default_factory=dict)
    xg: dict[tuple[str, str], float] = field(default_factory=dict)
    xi: dict[tuple[str, str], float] = field(default_factory=dict)

    va: dict[tuple[str, str], float] = field(default_factory=dict)
    regy: dict[str, float] = field(default_factory=dict)
    yc: dict[str, float] = field(default_factory=dict)
    yg: dict[str, float] = field(default_factory=dict)
    yi: dict[str, float] = field(default_factory=dict)
    uh: dict[str, float] = field(default_factory=dict)
    ug: dict[str, float] = field(default_factory=dict)
    us: dict[str, float] = field(default_factory=dict)
    u: dict[str, float] = field(default_factory=dict)
    phi: dict[str, float] = field(default_factory=dict)
    phip: dict[str, float] = field(default_factory=dict)
    pcons: dict[str, float] = field(default_factory=dict)
    rsav: dict[str, float] = field(default_factory=dict)
    xigbl: float | None = None
    pigbl: float | None = None
    arent: dict[str, float] = field(default_factory=dict)
    facty: dict[str, float] = field(default_factory=dict)
    ytax_ind: dict[str, float] = field(default_factory=dict)

    gdpmp: dict[str, float] = field(default_factory=dict)
    rgdpmp: dict[str, float] = field(default_factory=dict)
    ev: dict[str, float] = field(default_factory=dict)
    cv: dict[str, float] = field(default_factory=dict)

    gdpmp: dict[str, float] = field(default_factory=dict)
    rgdpmp: dict[str, float] = field(default_factory=dict)
    ev: dict[str, float] = field(default_factory=dict)
    cv: dict[str, float] = field(default_factory=dict)

    pnum: float | None = None
    pabs: dict[str, float] = field(default_factory=dict)
    walras: float | None = None

    # Income / capital / tax-aggregate vars exported by GAMS that feed eq_facty,
    # eq_ytax_ind, eq_kapEnd, eq_psave, etc. Seeding these removes phantom
    # residuals at the GAMS point (they were left at init before).
    pi: dict[str, float] = field(default_factory=dict)
    kstock: dict[str, float] = field(default_factory=dict)
    kapEnd: dict[str, float] = field(default_factory=dict)
    ytax: dict[tuple[str, str], float] = field(default_factory=dict)
    ytaxTot: dict[str, float] = field(default_factory=dict)
    ytaxshr: dict[str, float] = field(default_factory=dict)
    xcshr: dict[str, float] = field(default_factory=dict)
    zcons: dict[str, float] = field(default_factory=dict)
    nd: dict[str, float] = field(default_factory=dict)
    chif: dict[str, float] = field(default_factory=dict)
    savf: dict[str, float] = field(default_factory=dict)
    psave: dict[str, float] = field(default_factory=dict)
    pgdpmp: dict[str, float] = field(default_factory=dict)
    pmuv: dict[str, float] = field(default_factory=dict)
    pwfact: dict[str, float] = field(default_factory=dict)
    rorc: dict[str, float] = field(default_factory=dict)
    rore: dict[str, float] = field(default_factory=dict)
    rorg: dict[str, float] = field(default_factory=dict)
    pfy: dict[str, float] = field(default_factory=dict)
    pm: dict[str, float] = field(default_factory=dict)
    pva: dict[str, float] = field(default_factory=dict)
    pnd: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_gdx(
        cls, gdx_path: Path, sets: GTAPSets, *, period: str | None = None
    ) -> GTAPVariableSnapshot:
        """Extract a snapshot from a GAMS result GDX.

        A multi-period GAMS reference carries base/check/shock on the last index;
        ``period`` keeps that period only and drops it from the keys.
        """
        gdx_data = read_gdx(gdx_path)

        def one_period(values: dict[Any, float]) -> dict[Any, float]:
            if period is None:
                return values
            out: dict[Any, float] = {}
            for key, value in values.items():
                if isinstance(key, tuple) and key and key[-1] == period:
                    rest = key[:-1]
                    out[rest[0] if len(rest) == 1 else rest] = value
            return out

        def read_level(name: str) -> dict[Any, float]:
            try:
                values = read_variable_values(gdx_data, name)
                return one_period(
                    {
                        key: float(attrs.get("level", 0.0))
                        for key, attrs in values.items()
                    }
                )
            except Exception:
                try:
                    values = read_parameter_values(gdx_data, name)
                    return one_period(
                        {key: float(value) for key, value in values.items()}
                    )
                except Exception:
                    return {}

        pnum_values = read_level("pnum")
        walras_values = read_level("walras")

        return cls(
            xp=read_level("xp"),
            x=read_level("x"),
            xs=read_level("xs"),
            xds=read_level("xds") or read_level("xd"),
            xd=read_level("xda") or read_level("xd"),
            px=read_level("px"),
            pp=read_level("pp"),
            ps=read_level("ps"),
            pd=read_level("pd"),
            pa=read_level("pa"),
            paa=read_level("paa") or read_level("pa"),
            pdp=read_level("pdp"),
            pmt=read_level("pmt"),
            pmcif=read_level("pmcif"),
            pet=read_level("pet"),
            pe=read_level("pe"),
            pefob=read_level("pefob"),
            xe=read_level("xe"),
            xw=read_level("xw"),
            xmt=read_level("xmt"),
            xet=read_level("xet"),
            xaa=read_level("xaa") or read_level("xa"),
            xwmg=read_level("xwmg"),
            xmgm=read_level("xmgm"),
            pwmg=read_level("pwmg"),
            xtmg={
                (k if isinstance(k, tuple) else (k,)): v
                for k, v in read_level("xtmg").items()
            },
            ptmg=_normalize_singleton_keys(read_level("ptmg")),
            xf=read_level("xf"),
            xft=read_level("xft"),
            pf=read_level("pf"),
            pfa=read_level("pfa"),
            pft=read_level("pft"),
            pfact=read_level("pfact"),
            xc=read_level("xc"),
            xg=read_level("xg"),
            xi=read_level("xi"),
            regy=read_level("regy"),
            yc=read_level("yc"),
            yg=read_level("yg"),
            yi=read_level("yi"),
            pnum=float(next(iter(pnum_values.values()))) if pnum_values else None,
            pabs=read_level("pabs"),
            ug=read_level("ug"),
            arent=read_level("arent"),
            facty=read_level("facty") or read_level("factY"),
            walras=float(next(iter(walras_values.values()))) if walras_values else None,
        )

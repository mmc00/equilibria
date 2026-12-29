"""Criterio 1 del ShockBlock: sin shock, el modelo es el MISMO sistema que antes.

Evalua el residuo de cada fila activa de los 3 periodos (gtap7_3x3, cierre puro)
en un punto perturbado de forma determinista, y lo compara con el mismo calculo
hecho sobre ``main`` 3f3fe5f, anterior al ShockBlock (fixture JSON). Con los
instrumentos en su benchmark (lambdava=1, aft=aft0) cada residuo tiene que dar
igual: una ecuacion reescrita, un coeficiente movido o una fila de mas/de menos
lo rompen.

El punto se perturba (no se evalua en el benchmark) porque ahi casi todo residuo
es ~0 y el test no distinguiria dos formulas distintas. El punto de partida es el
de la referencia (fixture PUNTO), no el valor inicial del modelo actual: corregir
un nivel inicial (p.ej. pefob, xp o xg_agg contra cal.gms) movia el punto y hacia
fallar el test sin que cambiara ninguna ecuacion.

Regenerado 2026-10-22 (betaP/betaG/betaS con phiP = Σ xcshr·eh): cambian 44 de
3390 filas, todas eq_yc/eq_yg/eq_rsav/eq_u/eq_phi; el nombre del fixture conserva
el commit de origen.
Regenerado 2026-10-23 (pnum registrado como instrumento del ShockBlock): cambian 3
filas, eq_pnum[shock] y eq_ptmg[*,shock], las que leen pnum: antes pnum[shock]
llegaba libre a la evaluacion y la preparacion lo fijaba en 1,5 (_SHOCK_PNUM, que el
solver real pisaba con 1,0); ahora queda fijo en 1,0.
Regenerado 2026-10-24 (psave como GTAP v7: chiSave, no el chiSave**2 de GAMS):
cambian 2 filas, eq_chisave[base] y eq_chisave[shock]; el residuo queda a la mitad
(el ajuste en log es la mitad del de antes).
Regenerado 2026-10-24 (2) (chiSave del check/shock como Tornqvist contra base):
cambian 2 filas, eq_chisave[check] y eq_chisave[shock].
Regenerated 2026-11-02 (the default "gams" subsidy basis is the official net wedge
EVFP - EVFB, #191/#193; main 9a7e9c09 reproduces the previous fixture exactly): 430
of 3390 rows change, all on the factor, VA and income side: eq_xfeq 108, eq_pfaeq
102, eq_nd/eq_po/eq_pvaeq/eq_va/eq_x 27 each, eq_pxeq 22, eq_ytax 18, and
eq_phi/eq_rsav/eq_u/eq_yc/eq_yg 9 each.
Regenerated 2026-12-17 (gtap7_3x3 is GTAP 10A, MAR-326): the data changed, so the
point and the residuals were both rewritten on this repo's own src; the file names
keep the commit of origin.
Regenerated 2026-12-22 (eq_pmteq written relative to pmt, MAR-371): 27 of 3390 rows
change, all eq_pmteq; the point is the same.
Regenerated 2026-12-29 (eq_paa written relative to pa, MAR-373): 171 of 3390 rows
change, all eq_paa; the point is the same.

Regenerate ONLY when the model or the data change on purpose:
    python tests/templates/gtap/test_no_shock_identical_to_main.py <repo_root> <out> [<point>]
With <point>, the starting point (every variable's value as the model builds it) is
written there first and the residuals are evaluated from it.
"""

from __future__ import annotations

import gzip
import json
import math
import pathlib
import sys
import zlib

from equilibria.sources import dataset_dir

ROOT = pathlib.Path(__file__).resolve().parents[3]
GOLDEN = (
    dataset_dir("gtap7_3x3_equilibria_no_shock") / "no_shock_residuals_3f3fe5f.json.gz"
)
PUNTO = dataset_dir("gtap7_3x3_equilibria_no_shock") / "no_shock_point_3f3fe5f.json.gz"
REL_TOL = 1e-9
_PINNED = ("dintx", "mintx")


def _model():
    """The no-shock model of gtap7_3x3, pure closure, as built today."""

    from equilibria.templates.gtap import GTAPParameters
    from equilibria.templates.gtap.gtap_block_model import build_block_model
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    d = dataset_dir("gtap7_3x3")
    p = GTAPParameters()
    p.load_from_har(
        basedata_path=d / "basedata.har",
        sets_path=d / "sets.har",
        default_path=d / "default.prm",
        baserate_path=d / "baserate.har",
    )
    gc = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=False,
        numeraire="pnum",
    )
    m, _ = build_block_model(p, p.sets, gc, list(p.sets.r)[-1])
    return m


def residuos() -> dict[str, float]:
    """{fila: body - cota} en el punto perturbado; solo filas activas."""
    from pyomo.environ import Constraint, Var, value

    m = _model()
    punto = json.loads(gzip.decompress(PUNTO.read_bytes())) if PUNTO.exists() else {}
    for v in m.component_data_objects(Var):
        if not v.fixed and v.name in punto:
            v.set_value(punto[v.name], skip_validation=True)
    for v in m.component_data_objects(Var):
        # dintx/mintx estan clavadas a su objetivo de benchmark por su propia fila
        # (eq_dintxeq/eq_mintxeq): fuera de ese objetivo la recaudacion (eq_ytax,
        # que las lee vivas como GAMS) no significa nada. Se dejan en benchmark.
        if v.fixed or v.value is None or v.parent_component().name in _PINNED:
            continue
        # +-1% segun el nombre: determinista y distinto por celda.
        v.set_value(
            v.value * (1.0 + 0.01 * ((zlib.crc32(v.name.encode()) % 7) - 3) / 3)
        )
    out = {}
    for c in m.component_data_objects(Constraint, active=True):
        bound = c.upper if c.upper is not None else c.lower
        out[c.name] = float(value(c.body)) - (
            float(value(bound)) if bound is not None else 0.0
        )
    return out


def test_sin_shock_cada_fila_da_lo_mismo_que_antes_del_shockblock():
    want = json.loads(gzip.decompress(GOLDEN.read_bytes()))
    got = residuos()
    assert set(got) == set(want), (
        f"filas solo ahora: {sorted(set(got) - set(want))[:5]}; "
        f"solo antes: {sorted(set(want) - set(got))[:5]}"
    )
    assert len(got) > 3000, f"comparacion vacua: {len(got)} filas"
    distintas = [
        (k, want[k], got[k])
        for k in want
        if not math.isclose(got[k], want[k], rel_tol=REL_TOL, abs_tol=1e-12)
    ]
    assert not distintas, f"{len(distintas)} filas cambiaron; ej {distintas[:3]}"


if __name__ == "__main__":
    # Generador del fixture: correr con el `src` del checkout de referencia primero.
    ref = pathlib.Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(ref / "src"))
    ROOT = ref
    import equilibria

    assert str(ref / "src") in equilibria.__file__, equilibria.__file__
    if len(sys.argv) > 3:
        from pyomo.environ import Var

        start = {
            v.name: float(v.value)
            for v in _model().component_data_objects(Var)
            if v.value is not None
        }
        PUNTO = pathlib.Path(sys.argv[3])
        PUNTO.write_bytes(gzip.compress(json.dumps(start, sort_keys=True).encode()))
        print("point:", len(start))
    pathlib.Path(sys.argv[2]).write_bytes(
        gzip.compress(json.dumps(residuos(), sort_keys=True).encode())
    )
    print("filas:", len(residuos()))

"""Every variable of a GAMS solution against the blocks model, cell by cell.

Solves base -> check -> shock (+10 % power of every import tariff) on the core
driver and walks every variable of the GAMS GDX recorded under data/, counting the
cells that match, diverge or are missing in the base and in the shock:

  nus333   ``gams_mcp_gtap_ifsub0_fbep-zero``: every cell matches but the shock's
           psave, chiSave and us (5 cells, 1.3e-3), where equilibria follows GTAP v7
           and not GAMS (test_nus333_psave_gtap)
  9x10     ``gams_mcp_gtap_ifsub1_fbep-zero``: every cell matches

GAMS also stores its exogenous inputs and reporting symbols as variables (axp, etax,
incelas...). The blocks model carries them as data or does not report them: they are
listed as not compared and stay out of the cell counts.

Pass --csv PATH to write the rows of the docs benchmark page.

    uv run python scripts/gtap/diff_gams_full.py --dataset nus333
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "gtap"))

from _diff_core import (  # noqa: E402
    build_derived,
    diff_phase_rows,
    find_py_var,
    git_short_sha,
    list_populated_vars,
    write_csv,
)

from equilibria.sources import dataset_dir, reference  # noqa: E402

PHASES = ("base", "shock")
# Block variables GAMS names otherwise; its xg is the government's total.
GAMS_NAMES = {"xg_agg": "xg", "p_rai": "p"}
REFERENCES = {
    "nus333": {"form": "mcp", "mode": "gtap", "ifsub": 0, "fbep": "zero"},
    "9x10": {"form": "mcp", "mode": "gtap", "ifsub": 1, "fbep": "zero"},
}


class Case(NamedTuple):
    """The inputs of one run: parameters, closure, residual region and shock."""

    params: Any
    closure: Any
    residual_region: str
    shock: dict[str, Any]


class Solved(NamedTuple):
    """The solved Pyomo model, and per period its code and the residual PATH left
    (NaN for the base, which is not solved)."""

    model: Any
    codes: dict[str, int]
    residuals: dict[str, float]


def nus333_closure() -> Any:
    """The nus333 closure GAMS uses (comp_nus333.gms). ``fix_endowments=False`` and
    ``gams_factor_pairing=True`` leave xft free with its supply row, GAMS's MCP pair;
    with the defaults pft has no anchor and the base prices come out 16-50 % off."""
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    return GTAPClosureConfig(
        if_sub=False,
        rmuv=("ROW",),
        imuv=("MFG",),
        fix_endowments=False,
        gams_factor_pairing=True,
    )


def load_case(dataset: str) -> Case:
    from equilibria.templates.gtap import GTAPParameters
    from equilibria.templates.gtap.shocks import uniform

    p = GTAPParameters()
    if dataset == "nus333":
        from equilibria._local_refs import nus333_dir

        d = nus333_dir()
        p.load_from_har(
            basedata_path=d / "basedata.har",
            sets_path=d / "sets.har",
            default_path=d / "default.prm",
            baserate_path=d / "baserate.har",
        )
        closure, rr = nus333_closure(), "ROW"
    else:
        from equilibria.templates.gtap.gtap_contract import build_gtap_contract

        p.load_from_gdx(dataset_dir(dataset) / f"basedata-{dataset}.gdx")
        contract = build_gtap_contract("gtap_standard7_9x10")
        closure = contract.closure.model_copy(update={"if_sub": False})
        rr = list(p.sets.r)[-1]
    return Case(p, closure, rr, {"imptx": uniform(10)})


def solve_case(case: Case) -> Solved:
    """The base is the calibrated point, as in GAMS, and is not solved."""
    from _core_run import solve_on_core

    from equilibria._local_refs import path_capi_src

    sys.path.insert(0, str(path_capi_src()))
    m, codes, res = solve_on_core(
        case.params,
        case.closure,
        case.residual_region,
        mode="gtap",
        solve_check=True,
        shock=case.shock,
    )
    residuals = {t: float(r["residual"]) for t, r in res.items()}
    return Solved(m, codes, residuals)


def levels_view(levels: Mapping[str, Mapping[tuple, float]]) -> Any:
    """A model holding ``{variable: {cell: level}}``, for the single-period lookups
    of ``_diff_core``."""
    import pyomo.environ as pyo

    view = pyo.ConcreteModel()
    for var, cells in levels.items():
        if not cells or var in GAMS_NAMES.values():
            continue
        name = GAMS_NAMES.get(var, var)
        if list(cells) == [()]:
            view.add_component(name, pyo.Var(initialize=cells[()]))
            continue
        flat = {k[0] if len(k) == 1 else k: v for k, v in cells.items()}
        view.add_component(name, pyo.Var(list(flat), initialize=flat))
    return view


def period_view(m: Any, period: str) -> Any:
    """``levels_view`` of one period of ``m``'s variables."""
    import pyomo.environ as pyo

    levels: dict[str, dict[tuple, float]] = {}
    for var in m.component_objects(pyo.Var):
        cells = levels.setdefault(var.name, {})
        for idx, cell in var.items():
            key = idx if isinstance(idx, tuple) else (idx,)
            if key[-1] == period and cell.value is not None:
                cells[key[:-1]] = float(cell.value)
    return levels_view(levels)


def _strip_prefixes(key: tuple) -> tuple:
    """GAMS names commodities c_* and activities a_*; the HAR datasets do not."""
    return tuple(
        k[2:] if isinstance(k, str) and k.startswith(("c_", "a_")) else k for k in key
    )


def diff_against(
    solved: Solved,
    gdx: Path,
    dataset: str,
    *,
    seconds: float = 0.0,
    tol_rel: float = 1e-3,
    tol_abs: float = 1e-6,
) -> tuple[list[dict], dict[str, dict[str, int]], list[str]]:
    """(CSV rows, counts per phase, GAMS variables with no counterpart) of ``solved``
    against ``gdx``. ``seconds`` is the wall time of the whole run."""
    names = list_populated_vars(gdx)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[dict] = []
    counts: dict[str, dict[str, int]] = {}
    not_compared: list[str] = []
    for phase in PHASES:
        view = period_view(solved.model, phase)
        derived = {
            k: v for k, v in build_derived(view).items() if k not in ("pg", "xg")
        }
        not_compared = [
            n for n in names if find_py_var(view, n, derived=derived)[0] is None
        ]
        phase_rows, counts[phase] = diff_phase_rows(
            dataset=dataset,
            phase=phase,
            var_names=[n for n in names if n not in not_compared],
            gdx_path=gdx,
            model_py=view,
            tol_rel=tol_rel,
            tol_abs=tol_abs,
            residual=solved.residuals[phase],
            git_sha=git_short_sha(ROOT),
            generated_at=stamp,
            derived=derived,
            key_remap=_strip_prefixes if dataset == "nus333" else None,
            solve_seconds=seconds,
        )
        rows += phase_rows
    return rows, counts, not_compared


def print_report(rows: list[dict], counts: dict, not_compared: list[str]) -> None:
    for r in rows:
        if r["var"] != "__SUMMARY__" and (int(r["diverge"]) or int(r["missing"])):
            print(
                f"  {r['phase']:<6}{r['var']:<12}{r['cells']:>7} cells "
                f"{r['diverge']:>6} diverge {r['missing']:>6} missing "
                f"max_rel={r['max_rel_err']}"
            )
    for phase, c in counts.items():
        rate = 100.0 * c["cells_match"] / c["cells_total"] if c["cells_total"] else 0.0
        print(f"{phase}: {c['cells_match']}/{c['cells_total']} cells ({rate:.2f} %)")
    print(f"not compared ({len(not_compared)}): {', '.join(not_compared)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--dataset", choices=sorted(REFERENCES), default="nus333")
    ap.add_argument("--tol-rel", type=float, default=1e-3)
    ap.add_argument("--tol-abs", type=float, default=1e-6)
    ap.add_argument("--csv", type=Path, help="write the rows of the benchmark page")
    args = ap.parse_args()

    gdx = reference(args.dataset, "gams", **REFERENCES[args.dataset]) / "out.gdx"
    t0 = time.perf_counter()
    solved = solve_case(load_case(args.dataset))
    seconds = time.perf_counter() - t0
    print(f"codes {solved.codes}, {seconds:.1f} s")
    if set(solved.codes.values()) != {1}:
        print("a period did not solve: nothing to compare", file=sys.stderr)
        return 1
    rows, counts, not_compared = diff_against(
        solved,
        gdx,
        args.dataset,
        seconds=seconds,
        tol_rel=args.tol_rel,
        tol_abs=args.tol_abs,
    )
    print_report(rows, counts, not_compared)
    if args.csv:
        write_csv(args.csv, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

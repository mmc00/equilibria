"""GTAP's prep snapshot: the eight cases and the shim the GTAP tests import.

The snapshot itself is ``equilibria.backends.prep_snapshot`` (MAR-218): the hash of
every Pyomo component before each solve and at the end of a run whose solves the
GTAP seam (``templates/gtap/prep_snapshot_seam.py``) skips, so no PATH is needed
(about 0.5 s per case on gtap7_3x3). A saved snapshot then says which Var or
equation changed, in which call.

The saved one (``FIXTURE``) was taken by the old Pyomo multiperiod driver, and the
core reproduces it hash for hash. Retake it on purpose only, with
``scripts/dev/regen_prep_snapshot.py --template gtap``.
"""

from __future__ import annotations

from typing import Any

from equilibria.backends import prep_snapshot as ps
from equilibria.sources import dataset_dir

DATASET = dataset_dir("gtap7_3x3")
FIXTURE = dataset_dir("gtap7_3x3_equilibria_prep_snapshot") / "prep_snapshot.json"

# Each case: (mode, if_sub, build options, driver options). The "shock" option is
# not a driver option: apply_shock writes it in the ShockBlock. They cover every
# recipe: base, normal check, check copied from base (F3.5), shock, in both modes,
# and the option branches (seed_from_prior, mute_welfare, skip_base_solve,
# solve_check, an instrument shock).
CASES: dict[str, tuple[str, bool, dict[str, Any], dict[str, Any]]] = {
    "gtap_ifsub0": ("gtap", False, {}, {}),
    "gtap_ifsub1": ("gtap", True, {}, {}),
    "altertax_ifsub0": ("altertax", False, {}, {}),
    "altertax_ifsub1": ("altertax", True, {}, {}),
    "altertax_options_off": (
        "altertax",
        False,
        {},
        {
            "seed_from_prior": True,
            "mute_welfare": False,
            "skip_base_solve": True,
        },
    ),
    "gtap_f35": ("gtap", False, {"base_calibrated": True}, {}),
    "gtap_f35_solve_check": (
        "gtap",
        False,
        {"base_calibrated": True},
        {"solve_check": True},
    ),
    "gtap_lambdava": (
        "gtap",
        False,
        {},
        {"shock": {"lambdava": {("USA", "Mnfcs"): 10.0}}},
    ),
}


def _load_params():
    from equilibria.templates.gtap import GTAPParameters

    p = GTAPParameters()
    p.load_from_har(
        basedata_path=DATASET / "basedata.har",
        sets_path=DATASET / "sets.har",
        default_path=DATASET / "default.prm",
        baserate_path=DATASET / "baserate.har",
    )
    return p


def case_run(case: str) -> tuple[Any, Any, Any]:
    """``(template, recipe, shock)`` of one case on the core: ``GTAP`` and
    ``gtap_static`` with the case's old driver options mapped to the recipe's
    arguments."""
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP

    mode, if_sub, build_kw, drive_kw = CASES[case]
    closure = GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=if_sub,
        numeraire="pnum",
    )
    drive_kw = dict(drive_kw)
    shock = drive_kw.pop("shock", None)
    bc = bool(build_kw.get("base_calibrated", False))
    kw = {k: v for k, v in drive_kw.items() if k != "skip_base_solve"}
    template = GTAP(_load_params(), closure, base_calibrated=bc)
    recipe = gtap_static(
        mode,
        base_calibrated=bc,
        solve_base=not drive_kw.get("skip_base_solve", False),
        **kw,
    )
    return template, recipe, shock


def quiet_caches(monkeypatch) -> None:
    """No disk cache in a snapshot run: a seed-cache hit would skip the settle."""
    monkeypatch.setenv("EQUILIBRIA_SEED_CACHE_DISABLE", "1")
    monkeypatch.delenv("EQUILIBRIA_GTAP_MODEL_CACHE", raising=False)
    monkeypatch.delenv("EQUILIBRIA_GTAP_SHOCK_CONTINUATION", raising=False)


def seam() -> Any:
    """The seam that skips every GTAP solve of a snapshot run."""
    from equilibria.templates.gtap.prep_snapshot_seam import gtap_fake_seam

    return gtap_fake_seam()


def take(case: str, monkeypatch) -> list[dict]:
    """The case's shots, in order: one per solver call (named after its closure)
    and a final one."""
    quiet_caches(monkeypatch)
    template, recipe, shock = case_run(case)
    return ps.take(template, recipe, shock=shock, seam=seam())


def load_fixture() -> dict:
    if not FIXTURE.exists():
        return {}
    return ps.load(FIXTURE)


diff = ps.diff

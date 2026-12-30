"""The gtap7_* datasets: the consolidated GDX of each and the form test's oracle.

``DATASETS`` tells ``nl_compare.py --skip-python`` which data the GAMS .nl is written
from. ``build_model`` builds the old single-period model (``GTAPModelEquations``),
which only ``tests/templates/gtap/test_gtap_blocks_form.py`` still reads, as the oracle
of the blocks' written form; both go together (``R-MONOLITH`` in docs/roadmap.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from equilibria.sources import dataset_dir


@dataclass
class ParityDataset:
    name: str
    agg_gdx: Path | None  # sets and parameters in one GDX, or None if not recorded


def _registry() -> dict[str, ParityDataset]:
    out = {}
    for name in (
        "gtap7_3x3",
        "gtap7_3x4",
        "gtap7_5x5",
        "gtap7_10x7",
        "gtap7_15x10",
        "gtap7_20x41",
    ):
        d = dataset_dir(name)
        if (d / "basedata.har").exists():
            gdx = d / "v7_consolidated.gdx"
            out[name] = ParityDataset(name, gdx if gdx.exists() else None)
    return out


DATASETS = _registry()


def build_model(name: str):
    """The base model of ``name`` in the old single-period form, not closed."""
    from equilibria.templates.gtap import GTAPParameters
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
    from equilibria.templates.gtap.gtap_model_equations import GTAPModelEquations

    d = dataset_dir(name)
    p = GTAPParameters()
    p.load_from_har(
        basedata_path=d / "basedata.har",
        sets_path=d / "sets.har",
        default_path=d / "default.prm",
        baserate_path=d / "baserate.har",
    )
    # fix_endowments=False: xft stays free with its supply row, GAMS's MCP pair
    closure = GTAPClosureConfig(if_sub=False, fix_endowments=False)
    return GTAPModelEquations(
        p.sets, p, residual_region=list(p.sets.r)[-1], closure=closure
    ).build_model()

"""The gtap7_* datasets and the consolidated GDX of each.

``DATASETS`` tells ``nl_compare.py --skip-python`` which data the GAMS .nl is written
from.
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

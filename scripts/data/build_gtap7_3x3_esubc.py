"""Write data/gtap7/gtap7_3x3_esubc: gtap7_3x3 with ESUBT and ESUBC different (MAR-411).

In every GTAP v7 base of the repository the two elasticities are equal, so a model that
reads one in the place of the other gives the same numbers. Here ESUBT is 0.3 and ESUBC
goes from 0 to 0.8, another value in each cell; the flows and the other parameters are
those of gtap7_3x3.

    uv run python scripts/data/build_gtap7_3x3_esubc.py
"""

from __future__ import annotations

import runpy
import shutil

import numpy as np

from equilibria.babel.har import read_har
from equilibria.babel.har.writer import write_har
from equilibria.sources import dataset_dir

SOURCE = dataset_dir("gtap7_3x3")
OUT = SOURCE.with_name("gtap7_3x3_esubc")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name in ("basedata.har", "baserate.har", "sets.har"):
        shutil.copyfile(SOURCE / name, OUT / name)
    prm = read_har(SOURCE / "default.prm")
    shape = prm["ESBC"].array.shape
    prm["ESBT"].array = np.full(shape, 0.3)
    prm["ESBC"].array = 0.1 * np.arange(np.prod(shape), dtype=float).reshape(shape)
    write_har(OUT / "default.prm", prm)
    tool = SOURCE.with_name("gams") / "tools" / "har_to_consolidated.py"
    runpy.run_path(str(tool))["write"](OUT, OUT / "v7_consolidated.gdx")


if __name__ == "__main__":
    main()

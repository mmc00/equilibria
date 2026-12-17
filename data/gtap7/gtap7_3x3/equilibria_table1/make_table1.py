"""Write ``table1_levels_gtap7_3x3.json.gz``: the levels of gtap7_3x3 (Table 1 of
the paper) solved by equilibria with the capFlex closure and PATH, compared with
the GEMSIM levels of the tm10 capFlex run. The oracle of
``tests/templates/gtap/test_default_tariff_shock.py::test_table1_3x3_keeps_its_solution``.

Usage (from the root, with PATH)::

    uv run python data/gtap7/gtap7_3x3/equilibria_table1/make_table1.py
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
from pathlib import Path

from equilibria.sources import dataset_dir, reference

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "gtap" / "compare_gempack_levels.py"
DATASET = "gtap7_3x3"


def main() -> None:
    spec = importlib.util.spec_from_file_location("compare_gempack_levels", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    levels, xscale = mod.solve(DATASET, "capFlex", "path")
    r = mod.run(
        levels,
        xscale,
        reference(
            DATASET,
            "gemsim",
            tab="gtapv7_levels",
            shock=10,
            steps="8-16-32",
            closure="capFlex",
        )
        / "sl4levels.har",
        dataset_dir(DATASET) / "basedata.har",
        reference(DATASET, "gempack", shock=10, steps="8-16-32", closure="capFlex")
        / "updated.har",
    )
    out = json.loads(r.to_json())
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    doc = {
        "source": f"make_table1.py at {sha} (compare_gempack_levels solve + run)",
        "overall": out["overall"],
        "cells": [
            [c["variable"], c["period"], c["index"], c["a"]]
            for c in out["cells"]
            if c["a"] is not None
        ],
    }
    path = Path(__file__).with_name(f"table1_levels_{DATASET}.json.gz")
    path.write_bytes(gzip.compress(json.dumps(doc, sort_keys=True).encode()))
    print(path, len(doc["cells"]), "cells", out["overall"]["pct_within"])


if __name__ == "__main__":
    main()

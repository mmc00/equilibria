"""Write ``eq_<dataset>_levels.json.gz``: the levels of equilibria solved with the
default closure of the GEMPACK fixture (capFlex, PATH), for the GTAP mapping
without PATH in CI. It is ``scripts/gtap/compare_gempack_levels.py`` (``solve`` +
``save_eq_json``), which does not use ``equilibria.compare`` to read the model.

Usage (from the root, with PATH)::

    PYTHONPATH=. uv run python data/gtap7/gtap7_3x3/equilibria_levels/make_eq_gtap7_levels.py gtap7_3x3
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "gtap" / "compare_gempack_levels.py"


def main(dataset: str) -> None:
    spec = importlib.util.spec_from_file_location("compare_gempack_levels", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    levels, xscale = mod.solve(dataset, "capFlex", "path")
    path = Path(__file__).with_name(f"eq_{dataset}_levels.json.gz")
    mod.save_eq_json(path, levels, xscale)
    print(path)


if __name__ == "__main__":
    main(sys.argv[1])

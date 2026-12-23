"""Retake a template's prep snapshot (MAR-218), on purpose only.

    uv run python scripts/dev/regen_prep_snapshot.py --template gtap|simple_open

A template's snapshot cases live in its test helper module, which gives
``CASES``, ``case_run(case) -> (template, recipe, shock)``, ``seam()`` (``None``
when the template has no seam of its own) and ``FIXTURE``, the snapshot file. The
script runs every case with no disk cache, writes ``FIXTURE`` and records its
folder (``write_source.py --kind data --no-run``).
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

from equilibria.backends import prep_snapshot as ps  # noqa: E402

TEMPLATES = {
    "gtap": ("tests.templates.gtap._period_snapshot", "gtap7"),
    "simple_open": ("tests.templates.simple_open._prep_snapshot", "simple_open"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--template", choices=sorted(TEMPLATES), required=True)
    a = ap.parse_args(argv)
    module, model = TEMPLATES[a.template]
    os.environ["EQUILIBRIA_SEED_CACHE_DISABLE"] = "1"
    for var in ("EQUILIBRIA_GTAP_MODEL_CACHE", "EQUILIBRIA_GTAP_SHOCK_CONTINUATION"):
        os.environ.pop(var, None)
    spec = importlib.import_module(module)
    cases = {}
    for case in sorted(spec.CASES):
        template, recipe, shock = spec.case_run(case)
        cases[case] = ps.take(template, recipe, shock=shock, seam=spec.seam())
        print(f"{case}: {len(cases[case])} shots", flush=True)
    fixture = Path(spec.FIXTURE)
    ps.write(fixture, cases)
    rel = fixture.parent.relative_to(ROOT / "data")
    dataset = f"{rel.parts[-2]}_{rel.parts[-1]}"
    return subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "dev" / "write_source.py"),
            "--folder", str(fixture.parent), "--kind", "data", "--model", model,
            "--dataset", dataset, "--no-run",
            "--license", "equilibria output (MIT, as the package)",
            "--source",
            f"equilibria prep snapshot of {a.template} (equilibria.backends."
            f"prep_snapshot, MAR-218): the hash of every Pyomo component before "
            f"each solve and at the end of a run with no solver, per case of "
            f"{module}. Retake on purpose with: uv run python "
            f"scripts/dev/regen_prep_snapshot.py --template {a.template}",
        ],
        check=False,
    ).returncode  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())

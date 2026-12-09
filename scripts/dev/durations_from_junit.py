"""Refresh .github/test_durations.json from the JUnit of a sharded CI run.

The serial ``test-durations.yml`` run no longer fits its 2 h timeout for the python
suite (MAR-324: 93 % at 2 h on 2026-12-09). Every ``tests.yml`` run already uploads
the JUnit of each python group (artifacts ``junit-python-*``), measured under
``-n 4``; this script divides those times by the median slowdown of ``-n 4`` over
the serial times already in the file, so the scale stays the one the planner
budget expects (the same method as 19cb559b).

    gh run download <run-id> -p 'junit-python-*' -D /tmp/junit
    python scripts/dev/durations_from_junit.py /tmp/junit [--gdxdump durations.json]

``--gdxdump`` takes the serial ``durations-gdxdump`` artifact of
``test-durations.yml``, which still fits its timeout. Entries of files the inputs do
not cover are kept while the file exists; everything else is replaced.
"""

from __future__ import annotations

import argparse
import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DURATIONS = ROOT / ".github/test_durations.json"
MIN_SECONDS_FOR_SCALE = 0.05  # shorter tests are noise for the slowdown ratio


def junit_seconds(folder: Path) -> dict[str, float]:
    """Seconds per pytest nodeid from every JUnit XML under ``folder`` (xunit1)."""
    out: dict[str, float] = {}
    for xml in sorted(folder.rglob("*.xml")):
        for case in ET.parse(xml).iter("testcase"):
            if case.find("skipped") is not None:
                continue
            file, cls, name = (
                case.get("file"),
                case.get("classname", ""),
                case.get("name"),
            )
            if not file or not name:
                continue
            # --dist loadgroup appends "@<xdist_group>" to the name.
            head, sep, group = name.rpartition("@")
            if sep and "[" not in group and "]" not in group:
                name = head
            module = file.removesuffix(".py").replace("/", ".")
            inner = cls[len(module) :].lstrip(".") if cls.startswith(module) else ""
            node = "::".join([file, *(inner.split(".") if inner else []), name])
            out[node] = out.get(node, 0.0) + float(case.get("time", 0.0))
    return out


def slowdown(parallel: dict[str, float], serial: dict[str, float]) -> float:
    ratios = [
        parallel[k] / serial[k]
        for k in parallel
        if serial.get(k, 0.0) > MIN_SECONDS_FOR_SCALE
    ]
    if len(ratios) < 100:
        raise SystemExit(f"only {len(ratios)} tests to scale against; refusing")
    return statistics.median(ratios)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("junit_dir", type=Path)
    parser.add_argument("--gdxdump", type=Path, help="serial durations-gdxdump JSON")
    args = parser.parse_args()

    old: dict[str, float] = json.loads(DURATIONS.read_text())
    parallel = junit_seconds(args.junit_dir)
    scale = slowdown(parallel, old)
    new = {k: round(v / scale, 3) for k, v in parallel.items()}
    if args.gdxdump:
        new.update(
            {k: round(v, 3) for k, v in json.loads(args.gdxdump.read_text()).items()}
        )

    covered = {k.split("::", 1)[0] for k in new}
    kept = {
        k: v
        for k, v in old.items()
        if k.split("::", 1)[0] not in covered and (ROOT / k.split("::", 1)[0]).exists()
    }
    out = dict(sorted({**kept, **new}.items()))
    DURATIONS.write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"slowdown {scale:.2f}; {len(new)} measured, {len(kept)} kept, "
        f"{len(old) - len(set(old) & set(out))} dropped; {len(out)} entries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""No GTAP 11 content left for the swapped datasets (MAR-326, design D8).

``scripts/data/scan_gtap_release.py`` lists, for the given dataset names, the
tracked HAR/PRM files whose DREL is not GTAP 10A and the GDX/golden files that hold
a number found only in the GTAP 11 base (the base committed before the swap,
``git show d2548cad``). The tests that need that commit skip without it (a shallow
clone).
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
import scan_gtap_release as scan_mod  # noqa: E402  # ty: ignore[import-not-found]

DATASETS = ("gtap6_3x3", "gtap7_3x3")
DATASETS_3X4 = ("gtap6_3x4", "gtap7_3x4")  # MAR-354
DATASETS_5X5 = ("gtap6_5x5", "gtap7_5x5")  # MAR-355
DATASETS_10X7 = ("gtap6_10x7", "gtap7_10x7")  # MAR-356


def _has_old_base() -> bool:
    r = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{scan_mod.OLD}^{{commit}}"],
        capture_output=True,
    )
    return r.returncode == 0


needs_old = pytest.mark.skipif(
    not _has_old_base(), reason=f"commit {scan_mod.OLD} not in this clone"
)


@needs_old
def test_3x3_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS) == []


@needs_old
def test_3x4_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS_3X4) == []


@needs_old
def test_5x5_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS_5X5) == []


@needs_old
def test_10x7_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS_10X7) == []


def _planted_golden(tmp_path: Path, values: list[float]) -> list[str]:
    golden = tmp_path / "tests" / "x" / "golden" / "planted_main.json.gz"
    golden.parent.mkdir(parents=True)
    body = {"gtap7_3x3": {"levels": {f"a{i}": repr(v) for i, v in enumerate(values)}}}
    golden.write_bytes(gzip.compress(json.dumps(body).encode(), mtime=0))
    clean = tmp_path / "tests" / "x" / "golden" / "clean_main.json"
    clean.write_text(json.dumps({"gtap7_3x3": {"a": "1.0"}}))
    return scan_mod.scan(tmp_path, ["gtap7_3x3"])


def _old_values(n: int) -> list[float]:
    old = sorted(scan_mod.old_only_values("gtap7_3x3"))
    assert len(old) >= n, "the GTAP 11 base has too few values of its own"
    step = len(old) // (n + 1)
    return [old[step * (i + 1)] for i in range(n)]


@needs_old
def test_a_golden_with_old_values_is_found(tmp_path: Path) -> None:
    """A planted golden naming gtap7_3x3 with MIN_HITS GTAP 11 base numbers."""
    found = _planted_golden(tmp_path, _old_values(scan_mod.MIN_HITS))
    assert len(found) == 1 and "planted_main.json.gz" in found[0]


@needs_old
def test_fewer_old_values_than_min_hits_are_chance(tmp_path: Path) -> None:
    """New data repeats an old number at 7 digits by chance (MAR-354: one per file on
    3x4; MAR-356: 3 to 8 per file on 10x7); a file needs MIN_HITS distinct old
    numbers to count."""
    assert _planted_golden(tmp_path, _old_values(scan_mod.MIN_HITS - 1)) == []


@needs_old
def test_a_har_with_another_release_is_found(tmp_path: Path) -> None:
    import dataclasses

    import numpy as np

    from equilibria.babel.har.reader import read_har
    from equilibria.babel.har.writer import write_har

    src = ROOT / "data" / "gtap7" / "gtap7_3x3" / "default.prm"
    h = dict(read_har(str(src)))
    drel = h["DREL"]
    h["DREL"] = dataclasses.replace(
        drel, array=np.array(["v11_2017"], dtype=drel.array.dtype)
    )
    out = tmp_path / "data" / "gtap7" / "gtap7_3x3" / "default.prm"
    out.parent.mkdir(parents=True)
    write_har(str(out), h)
    found = scan_mod.scan(tmp_path, ["gtap7_3x3"])
    assert found == ["data/gtap7/gtap7_3x3/default.prm: DREL v11_2017"]


@needs_old
def test_a_har_without_drel_holding_an_old_value_is_found(tmp_path: Path) -> None:
    """Result files (updated.har, sl4dump.har...) carry no DREL: judged by value."""
    from equilibria.babel.har.reader import read_har
    from equilibria.babel.har.writer import write_har

    src = ROOT / "data" / "gtap7" / "gtap7_3x3" / "basedata.har"
    h = {k: v for k, v in read_har(str(src)).items() if k != "DREL"}
    name = next(
        k
        for k, v in h.items()
        if v.array.dtype.kind == "f" and v.array.size >= scan_mod.MIN_HITS
    )
    for i, v in enumerate(_old_values(scan_mod.MIN_HITS)):
        h[name].array.flat[i] = v
    planted = tmp_path / "data" / "gtap7" / "gtap7_3x3" / "run" / "updated.har"
    planted.parent.mkdir(parents=True)
    write_har(str(planted), h)
    clean = planted.with_name("clean.har")
    write_har(str(clean), {k: v for k, v in read_har(str(src)).items() if k != "DREL"})
    found = scan_mod.scan(tmp_path, ["gtap7_3x3"])
    assert len(found) == 1 and "run/updated.har" in found[0], found

"""No GTAP 11 content left for the swapped datasets (MAR-326, design D8).

``scripts/data/scan_gtap_release.py`` lists, for the given dataset names, the
tracked HAR/PRM files whose DREL is not GTAP 10A and the GDX/golden files that hold
a number found only in the GTAP 11 base (the base committed before the swap,
``git show d2548cad``) beyond chance: more of them than the file's hits on a
shifted control set by ``MIN_HITS``, or by ``NOISE_K`` times the square root of the
control hits in a large file. The tests that need that commit skip
without it (a shallow clone).
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
import scan_gtap_release as scan_mod  # noqa: E402  # ty: ignore[import-not-found]

DATASETS = ("gtap6_3x3", "gtap7_3x3")
DATASETS_3X4 = ("gtap6_3x4", "gtap7_3x4")  # MAR-354
DATASETS_5X5 = ("gtap6_5x5", "gtap7_5x5")  # MAR-355
DATASETS_10X7 = ("gtap6_10x7", "gtap7_10x7")  # MAR-356
DATASETS_15X10 = ("gtap6_15x10", "gtap7_15x10")  # MAR-357
DATASETS_20X41 = ("gtap6_20x41", "gtap7_20x41")  # MAR-358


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


@needs_old
def test_15x10_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS_15X10) == []


@needs_old
def test_20x41_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS_20X41) == []


def _planted_golden(
    tmp_path: Path, values: Sequence[float], ds: str = "gtap7_3x3"
) -> list[str]:
    golden = tmp_path / "tests" / "x" / "golden" / "planted_main.json.gz"
    golden.parent.mkdir(parents=True)
    body = {ds: {"levels": {f"a{i}": repr(v) for i, v in enumerate(values)}}}
    golden.write_bytes(gzip.compress(json.dumps(body).encode(), mtime=0))
    clean = tmp_path / "tests" / "x" / "golden" / "clean_main.json"
    clean.write_text(json.dumps({ds: {"a": "1.0"}}))
    return scan_mod.scan(tmp_path, [ds])


def _spread(values: frozenset[float], n: int) -> list[float]:
    pool = sorted(values)
    assert len(pool) >= n, "too few values to plant"
    step = len(pool) // (n + 1)
    return [pool[step * (i + 1)] for i in range(n)]


def _old_values(n: int, ds: str = "gtap7_3x3") -> list[float]:
    return _spread(scan_mod.old_only_values(ds), n)


def _control_values(n: int, ds: str = "gtap7_3x3") -> list[float]:
    return _spread(scan_mod.control_values(ds), n)


def test_flagged_needs_the_margin_over_the_control() -> None:
    margin = scan_mod.MIN_HITS
    assert scan_mod.flagged(margin, 0)
    assert not scan_mod.flagged(margin - 1, 0)
    # up to (MIN_HITS / NOISE_K)^2 = 25 control hits the floor is MIN_HITS
    assert scan_mod.flagged(25 + margin, 25)
    assert not scan_mod.flagged(25 + margin - 1, 25)
    # past it the margin grows with the control's noise: 6 * sqrt(50) = 42.4
    assert scan_mod.required_margin(50) == pytest.approx(6 * 50**0.5)
    assert scan_mod.flagged(50 + 43, 50)
    assert not scan_mod.flagged(50 + 42, 50)
    # the 20x41 NLP out.gdx: 4,538 control hits need 405, chance gave at most 191
    assert scan_mod.required_margin(4538) == pytest.approx(404.2, abs=0.1)
    assert not scan_mod.flagged(4538 + 191, 4538)


@needs_old
def test_control_values_are_not_old_values() -> None:
    old = scan_mod.old_only_values("gtap7_3x3")
    control = scan_mod.control_values("gtap7_3x3")
    assert len(control) > 0.9 * len(old)
    assert not control & old


@needs_old
def test_a_golden_with_old_values_is_found(tmp_path: Path) -> None:
    """A planted golden naming gtap7_3x3 with MIN_HITS GTAP 11 base numbers and no
    control number (the margin is a plain floor)."""
    found = _planted_golden(tmp_path, _old_values(scan_mod.MIN_HITS))
    assert len(found) == 1 and "planted_main.json.gz" in found[0]


@needs_old
def test_a_golden_with_old_values_written_without_a_point_is_found(
    tmp_path: Path,
) -> None:
    """A golden may write a number with no decimal point ("12345670" for a value
    with no fraction at 7 digits): the same old numbers, written as integers, are
    found too (MAR-361)."""
    whole = frozenset(
        k for k in scan_mod.old_only_values("gtap7_3x3") if k >= 1e6 and k == int(k)
    )
    values = [int(v) for v in _spread(whole, scan_mod.MIN_HITS)]
    found = _planted_golden(tmp_path, values)
    assert len(found) == 1 and "planted_main.json.gz" in found[0], found


@needs_old
def test_fewer_old_values_than_min_hits_are_chance(tmp_path: Path) -> None:
    """New data repeats an old number at 7 digits by chance (MAR-354: one per file on
    3x4; MAR-356: 3 to 8 per file on 10x7); with no control number a file needs
    MIN_HITS distinct old numbers to count."""
    assert _planted_golden(tmp_path, _old_values(scan_mod.MIN_HITS - 1)) == []


@needs_old
def test_a_big_file_at_chance_level_is_not_found(tmp_path: Path) -> None:
    """A large new-data file meets old numbers about as often as control ones
    (MAR-357: 31 to 40 old against 46 to 58 control in a 15x10 out.gdx): past
    MIN_HITS old numbers, but no margin over the control, it is chance."""
    values = _old_values(45) + _control_values(45)
    assert _planted_golden(tmp_path, values) == []


@needs_old
def test_a_partial_leftover_in_a_big_file_is_found(tmp_path: Path) -> None:
    """About 100 GTAP 11 numbers left in a file that meets the control 50 times by
    chance: a margin of 50 is found (ten times the control would have missed it)."""
    values = _old_values(100) + _control_values(50)
    found = _planted_golden(tmp_path, values)
    assert (
        len(found) == 1
        and "100 numbers" in found[0]
        and "50 of the control" in found[0]
    )


@needs_old
def test_a_huge_file_at_chance_level_is_not_found(tmp_path: Path) -> None:
    """A file the size of a 20x41 GAMS out.gdx meets about 4,600 control numbers
    by chance and old ones a little more often (MAR-358: margins 75 to 191 on five
    shifted control sets): a margin of 191 is noise there, not GTAP 11."""
    n = 4600
    values = _old_values(n + 191, "gtap7_10x7") + _control_values(n, "gtap7_10x7")
    assert _planted_golden(tmp_path, values, "gtap7_10x7") == []


@needs_old
def test_a_partial_leftover_in_a_huge_file_is_found(tmp_path: Path) -> None:
    """The same file with three times the required margin of GTAP 11 numbers left
    (a GTAP 11 20x41 out.gdx holds ~165,000): found."""
    n = 4600
    extra = int(3 * scan_mod.required_margin(n))
    values = _old_values(n + extra, "gtap7_10x7") + _control_values(n, "gtap7_10x7")
    found = _planted_golden(tmp_path, values, "gtap7_10x7")
    assert len(found) == 1 and f"{n} of the control" in found[0]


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

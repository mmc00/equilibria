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


# Nine findings on 3x4 are coincidences, each traced to the GTAP 10A data (MAR-354);
# any other finding still fails:
# - 0.111336: imptx(ROW, c_Food, USA, shock) of the gtap NLP and MCP runs is
#   0.11133598 (base 0.11171023, the new data); the GTAP 11 VFM/EVFB(NatRes, Food,
#   ROW) was 111336.01, times 1e-6 0.11133601: equal at 7 digits only.
# - 1098.269: the updated EVFP(NatRes, Food, EGY) of the GAMS-parameter altertax run
#   is 1098.2688 (base 1090.3829 times the run's change); the GTAP 11 VMTS(ADV, Food,
#   USA, ROW) has the same float32 bits by chance.
_GTAP = "data/gtap7/gtap7_3x4/gams_{}/out.gdx: 1 numbers of the GTAP 11 gtap7_3x4 base (e.g. 0.111336)"
KNOWN_COINCIDENCES_3X4 = [
    *(_GTAP.format(f"{form}_gtap_{v}") for form in ("mcp", "nlp")
      for v in ("ifsub0_fbep-header", "ifsub0_fbep-zero", "ifsub1_fbep-header",
                "ifsub1_fbep-zero")),
    "data/gtap7/gtap7_3x4/gempack_altertax-gams_tms-rate10_s8-16-32/updated.har:"
    " 1 numbers of the GTAP 11 gtap7_3x4 base (e.g. 1098.269)",
]  # fmt: skip


@needs_old
def test_3x4_has_no_gtap11() -> None:
    assert scan_mod.scan(ROOT, DATASETS_3X4) == KNOWN_COINCIDENCES_3X4


@needs_old
def test_a_golden_with_an_old_value_is_found(tmp_path: Path) -> None:
    """A planted golden naming gtap7_3x3 and holding one GTAP 11 base number."""
    old = sorted(scan_mod.old_only_values("gtap7_3x3"))
    assert old, "the GTAP 11 base has no value of its own"
    golden = tmp_path / "tests" / "x" / "golden" / "planted_main.json.gz"
    golden.parent.mkdir(parents=True)
    body = {"gtap7_3x3": {"levels": {"a": repr(old[len(old) // 2])}}}
    golden.write_bytes(gzip.compress(json.dumps(body).encode(), mtime=0))
    clean = tmp_path / "tests" / "x" / "golden" / "clean_main.json"
    clean.write_text(json.dumps({"gtap7_3x3": {"a": "1.0"}}))
    found = scan_mod.scan(tmp_path, ["gtap7_3x3"])
    assert len(found) == 1 and "planted_main.json.gz" in found[0]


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

    old = sorted(scan_mod.old_only_values("gtap7_3x3"))
    src = ROOT / "data" / "gtap7" / "gtap7_3x3" / "basedata.har"
    h = {k: v for k, v in read_har(str(src)).items() if k != "DREL"}
    name = next(k for k, v in h.items() if v.array.dtype.kind == "f" and v.array.size)
    h[name].array.flat[0] = old[len(old) // 2]
    planted = tmp_path / "data" / "gtap7" / "gtap7_3x3" / "run" / "updated.har"
    planted.parent.mkdir(parents=True)
    write_har(str(planted), h)
    clean = planted.with_name("clean.har")
    write_har(str(clean), {k: v for k, v in read_har(str(src)).items() if k != "DREL"})
    found = scan_mod.scan(tmp_path, ["gtap7_3x3"])
    assert len(found) == 1 and "run/updated.har" in found[0], found

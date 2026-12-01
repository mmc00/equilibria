"""make_cmf.py: the 24 .cmf files of the horridge-shocks group (MAR-274).

Each is Horridge's fixcap.cmf or mobcap.cmf with only the INFILE, the shock and
the verbal description changed, plus ``start with mmnz`` on the big datasets.
"""

from __future__ import annotations

import sys

import pytest

from equilibria.sources import DATA_ROOT

sys.path.insert(0, str(DATA_ROOT / "horridge_shocks" / "tools"))
import make_cmf as gen  # noqa: E402  # ty: ignore[unresolved-import]

SMALL = DATA_ROOT / "horridge_simple"
DATASETS = ("horridge_simple", "horridge_simple_d050", "horridge_simple_d100")
SHOCK_LINE = {
    ("horridge_simple", "prod"): 'shock afac("Labor", "srv") = -10;',
    ("horridge_simple", "pfimp"): 'shock pfimp("mnf") = 10;',
    ("horridge_simple", "fqexp"): 'shock fqexp("agr") = 10;',
    ("horridge_simple", "ftot"): 'shock ftot("Gov") = 5;',
    ("horridge_simple_d050", "prod"): 'shock afac("Labor", IND) = uniform -2;',
    ("horridge_simple_d050", "pfimp"): 'shock pfimp("S2") = 10;',
    ("horridge_simple_d050", "fqexp"): 'shock fqexp("S3") = 10;',
    ("horridge_simple_d050", "ftot"): 'shock ftot("Gov") = 0.5;',
    ("horridge_simple_d100", "prod"): 'shock afac("Labor", IND) = uniform -2;',
    ("horridge_simple_d100", "pfimp"): 'shock pfimp("S2") = 10;',
    ("horridge_simple_d100", "fqexp"): 'shock fqexp("S3") = 10;',
    ("horridge_simple_d100", "ftot"): 'shock ftot("Gov") = 0.5;',
}


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines()]


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("shock", gen.SHOCKS)
@pytest.mark.parametrize("closure", ("fixcap", "mobcap"))
def test_committed_files_are_what_the_generator_writes(dataset, shock, closure) -> None:
    f = DATA_ROOT / dataset / f"{shock}_{closure}.cmf"
    assert f.read_bytes() == gen.cmf_bytes(dataset, shock, closure, root=DATA_ROOT)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("shock", gen.SHOCKS)
@pytest.mark.parametrize("closure", ("fixcap", "mobcap"))
def test_closure_is_horridges_and_only_infile_shock_change(
    dataset, shock, closure
) -> None:
    text = gen.cmf_bytes(dataset, shock, closure, root=DATA_ROOT).decode()
    got = _lines(text)
    ref = _lines((SMALL / f"{closure}.cmf").read_text())
    head = ref[: next(i for i, ln in enumerate(ref) if ln.startswith("Verbal"))]
    har = gen.DATASETS[dataset]["har"]
    head = [
        f"File INFILE = {har};" if ln.startswith("File INFILE") else ln for ln in head
    ]
    big = dataset != "horridge_simple"
    if big:
        i = head.index("steps = 4 6 8;")
        head.insert(i + 1, "start with mmnz = 4000000;")
    assert got[: len(head)] == head
    tail = [ln for ln in got[len(head) :] if ln]
    assert len(tail) == 2 and tail[0].startswith("Verbal Description =")
    want = SHOCK_LINE[(dataset, shock)]
    assert tail[1] == want
    assert ("mmnz" in text) is big
    assert "method = GRAGG" in text and "steps = 4 6 8;" in text


def test_the_closure_swaps_are_the_only_difference_between_fixcap_and_mobcap() -> None:
    a = _lines(
        gen.cmf_bytes("horridge_simple", "ftot", "fixcap", root=DATA_ROOT).decode()
    )
    b = _lines(
        gen.cmf_bytes("horridge_simple", "ftot", "mobcap", root=DATA_ROOT).decode()
    )
    swaps = [x for x in a if x.startswith("swap")]
    assert len(swaps) == 2
    assert [x for x in b if x.startswith("swap")] == []
    assert [x for x in b if x.startswith("!swap")] == ["!" + x for x in swaps]

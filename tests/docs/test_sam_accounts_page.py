"""The SAM tables of the guides are the ones of the data in the repo."""

import importlib.util
import sys
from pathlib import Path

import pytest

from equilibria.doctor.cases import CASES

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/dev/write_sam_guide.py"
spec = importlib.util.spec_from_file_location("write_sam_guide", SCRIPT)
assert spec and spec.loader
guide = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guide  # its dataclass looks its module up
spec.loader.exec_module(guide)


@pytest.mark.parametrize("model", guide.MODELS)
def test_the_sam_of_a_model_balances_and_fits_the_mother_sam(model):
    flows = guide.flows_of(model)
    assert guide.problems(flows, guide.MODELS[model].balanced) == []
    assert {a for k in flows for a in k} == set(guide.MODELS[model].names)


def test_a_gap_and_an_unknown_flow_are_seen():
    flows = guide.flows_of("pep")
    flows["COM", "HHD"] *= 1.01
    flows["REG", "ROW"] = 1.0
    text = "\n".join(guide.problems(flows))
    assert "COM: " in text
    assert "('REG', 'ROW'): not in the mother SAM" in text


def test_every_flow_of_the_mother_sam_is_in_some_model():
    # FLOWS is the union of the models, not a wish list
    used = {k for m in guide.MODELS for k in guide.flows_of(m)}
    assert set(guide.FLOWS) == used
    codes = {code for theme in guide.CODES.values() for code in theme}
    assert set(guide.FLOWS.values()) == codes


def test_the_two_gtap_versions_give_the_same_sam():
    # the same GTAP 10A data, from the headers of each version
    v7, v6 = guide.gtap7("gtap7/gtap7_3x3"), guide.gtap6("gtap6/gtap6_3x3")
    assert v7 == pytest.approx(v6, abs=1e-6 * guide.gdp(v7))


def test_the_page_says_which_models_doctor_has():
    # a model that enters doctor needs its column in sam_accounts.md
    ours = {"gtap" if m == "gtap7" else m for m in guide.MODELS}
    assert ours - set(CASES) == {"pep"}


def test_the_pages_are_up_to_date():
    pages = {page: page.read_text() for page in guide.PAGES}
    assert guide.render(pages) == pages, "run scripts/dev/write_sam_guide.py"


def test_the_drawings_are_up_to_date():
    for path, text in guide.drawings().items():
        assert path.read_text() == text, "run scripts/dev/write_sam_guide.py"


def test_a_drawing_has_only_the_flows_of_its_model():
    simple = guide.drawing("horridge_simple")
    assert ">100.0<" in simple  # value added is all of GDP
    assert simple.count("marker-end") == 8
    with_household = guide.drawing("gtap7")
    assert "regional household" in with_household
    assert "enterprises" not in with_household

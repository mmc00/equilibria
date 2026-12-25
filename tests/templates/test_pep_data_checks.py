"""A SAM with wrong data does not calibrate a PEP model (MAR-330): one thing is broken in
PEP's own SAM, the file is written again, and the calibrator must stop and say what."""

from pathlib import Path

import openpyxl
import pytest

from equilibria import load_bundled
from equilibria.babel.gdx.symbols import Parameter
from equilibria.babel.gdx.writer import write_gdx
from equilibria.babel.sam_loader import load_sam_4d
from equilibria.templates.data.pep import load_pep_sam
from equilibria.templates.pep_calibration_unified import PEPModelCalibrator
from equilibria.templates.pep_calibration_unified_dynamic import (
    PEPModelCalibratorDynamic,
    PEPModelCalibratorDynamicSAM,
    PEPModelCalibratorExcelDynamic,
    PEPModelCalibratorExcelDynamicSAM,
)
from equilibria.templates.pep_calibration_unified_excel import PEPModelCalibratorExcel

DATA = Path(__file__).parents[2] / "src/equilibria/templates/reference/pep2/data"
VAL_PAR = DATA / "VAL_PAR.xlsx"
CELL = ("I", "AGR", "J", "AGR")  # what agriculture buys from itself: 2,715
CALIBRATORS = {
    "xlsx": (
        PEPModelCalibratorExcel,
        PEPModelCalibratorExcelDynamic,
        PEPModelCalibratorExcelDynamicSAM,
    ),
    "gdx": (
        PEPModelCalibrator,
        PEPModelCalibratorDynamic,
        PEPModelCalibratorDynamicSAM,
    ),
}


def good() -> dict:
    return {tuple(k): v for k, v in load_pep_sam(DATA / "SAM-V2_0.xlsx").records}


def write(values: dict, path: Path) -> Path:
    """The SAM as an Excel table (two label rows, two label columns) or as a GDX."""
    if path.suffix == ".gdx":
        records = [(list(k), v) for k, v in values.items()]
        sam = Parameter(name="SAM", dimensions=4, domain=["*"] * 4, records=records)
        write_gdx(path, [sam])
        return path
    accounts = list(dict.fromkeys([k[:2] for k in values] + [k[2:] for k in values]))
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "SAM"
    for d in (0, 1):
        sheet.append([None, None, *(a[d] for a in accounts)])
    for a in accounts:
        sheet.append([*a, *(values.get((*a, *b)) for b in accounts)])
    book.save(path)
    return path


def renamed(values: dict, old: tuple, new: tuple) -> dict:
    def label(a: tuple) -> tuple:
        return new if a == old else a

    return {(*label(k[:2]), *label(k[2:])): v for k, v in values.items()}


@pytest.fixture(params=["xlsx", "gdx"])
def route(request) -> str:
    return request.param


def message(values: dict, route: str, tmp_path: Path, which: int = 0) -> str:
    path = write(values, tmp_path / f"sam.{route}")
    with pytest.raises(ValueError) as error:
        CALIBRATORS[route][which](path, VAL_PAR)
    assert str(path) in str(error.value)
    return str(error.value)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_the_same_sam_written_again_calibrates_the_same(route, which, tmp_path):
    path = write(good(), tmp_path / f"sam.{route}")
    state = CALIBRATORS[route][which](path, VAL_PAR).calibrate()
    assert state.gdp["GDP_BPO"] == pytest.approx(46707.0, rel=1e-12)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_one_cell_1_percent_off_is_named(route, which, tmp_path):
    values = good()
    values[CELL] *= 1.01
    text = message(values, route, tmp_path, which)
    assert "I.AGR does not balance" in text
    assert "J.AGR does not balance" in text
    assert "I.AGR <- J.AGR is too large" in text
    assert "by 27.15" in text


def test_the_limit_is_one_ten_thousandth_of_the_account(route, tmp_path):
    values = good()
    total = sum(v for k, v in values.items() if k[:2] == ("L", "SK"))
    cell = ("L", "SK", "J", "AGR")
    values[cell] += 0.5e-4 * total
    path = write(values, tmp_path / f"near.{route}")
    CALIBRATORS[route][0](path, VAL_PAR)
    values[cell] += 1e-4 * total
    assert "L.SK does not balance" in message(values, route, tmp_path)


def test_a_flow_that_cannot_be_negative(route, tmp_path):
    values = good()
    values[CELL] *= -1
    assert "I.AGR <- J.AGR is an intermediate use and is negative: -2,715" in message(
        values, route, tmp_path
    )


def test_a_missing_account(route, tmp_path):
    values = {k: v for k, v in good().items() if ("AG", "ROW") not in (k[:2], k[2:])}
    assert "no account AG.ROW" in message(values, route, tmp_path)


def test_a_category_the_model_does_not_read(route, tmp_path):
    values = renamed(good(), ("AG", "HRP"), ("AGENTS", "HRP"))
    text = message(values, route, tmp_path, which=1)
    assert "does not read the categories AGENTS" in text


def test_other_sectors_need_the_dynamic_calibrator(route, tmp_path):
    """With the sets of PEP V2.0 the sector was read as zero, with no error."""
    values = renamed(good(), ("J", "IND"), ("J", "MAN"))
    text = message(values, route, tmp_path)
    assert "the model has no J.MAN" in text
    assert "PEPModelCalibratorDynamic" in text
    CALIBRATORS[route][1](tmp_path / f"sam.{route}", VAL_PAR)


def test_an_account_with_another_label_is_mapped_before_the_check(route, tmp_path):
    values = renamed(good(), ("AG", "GVT"), ("AG", "GOV"))
    path = write(values, tmp_path / f"sam.{route}")
    calibrator = CALIBRATORS[route][2]
    calibrator(path, VAL_PAR, accounts={"gvt": "GOV"})
    with pytest.raises(ValueError, match="no account AG.GVT"):
        calibrator(path, VAL_PAR)


def test_a_gdx_with_no_sam():
    """It used to calibrate a model with a GDP of zero."""
    with pytest.raises(ValueError, match="no SAM can be read from it"):
        PEPModelCalibrator(DATA / "VAL_PAR.gdx", VAL_PAR)


def test_an_account_twice_in_the_sheet(tmp_path):
    path = write(good(), tmp_path / "sam.xlsx")
    book = openpyxl.load_workbook(path)
    sheet = book["SAM"]
    for column in (1, 2):
        sheet.cell(4, column).value = sheet.cell(3, column).value
    book.save(path)
    with pytest.raises(ValueError, match=r"the rows repeat L\.USK"):
        PEPModelCalibratorExcel(path, VAL_PAR)


def test_text_in_a_cell(tmp_path):
    path = write(good() | {CELL: "n.d."}, tmp_path / "sam.xlsx")
    with pytest.raises(ValueError, match="I.AGR <- J.AGR is not a number: 'n.d.'"):
        PEPModelCalibratorExcel(path, VAL_PAR)


def test_load_sam_4d_stops_unless_the_sam_is_raw(tmp_path):
    values = good()
    values[CELL] *= 1.01
    path = write(values, tmp_path / "sam.xlsx")
    with pytest.raises(ValueError, match="I.AGR does not balance"):
        load_sam_4d(path)
    assert load_sam_4d(path, check=False).get_value(*CELL) == pytest.approx(2742.15)


def test_the_default_sam_keeps_each_cell_in_its_column():
    """Goods and sectors share names; dropping the second ``AGR`` moved every later cell
    to another account (the wages of agriculture were read as paid by food)."""
    sam = load_pep_sam()
    assert len(sam.records) == 196
    assert sam.get_value("L", "USK", "J", "AGR") == 10002
    assert sam.get_value("L", "USK", "I", "FOOD") is None


def test_the_bundled_pep_calibrates():
    assert load_bundled("pep").calibrate().gdp["GDP_BPO"] == pytest.approx(46707.0)

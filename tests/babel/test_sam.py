"""Tests for SAM (Social Accounting Matrix) class."""

import numpy as np
import pandas as pd
import pytest

import equilibria.babel
import equilibria.sam_tools
from equilibria.babel import SAM
from equilibria.sam_tools import GRAS, export_sam, parse_sam


class TestSAM:
    """Interface checks for the Babel SAM wrapper."""

    @pytest.fixture
    def sample_sam_data(self):
        """Create sample SAM data."""
        accounts = ["sec1", "sec2", "labor", "capital", "hh"]
        data = [
            [10, 20, 0, 0, 30],
            [15, 25, 0, 0, 35],
            [25, 45, 0, 0, 0],
            [10, 20, 0, 0, 0],
            [0, 0, 70, 30, 0],
        ]
        return pd.DataFrame(data, index=accounts, columns=accounts)

    def test_sam_creation_from_dataframe(self, sample_sam_data):
        sam = SAM.from_dataframe(sample_sam_data, name="TestSAM")
        assert sam.name == "TestSAM"
        assert sam.data.shape == (5, 5)
        assert "AC" in sam.sets

    def test_sam_summary_and_serialization(self, sample_sam_data):
        sam = SAM.from_dataframe(sample_sam_data, name="Test")
        summary = sam.summary()
        serial = sam.to_dict()

        assert summary["name"] == "Test"
        assert summary["shape"] == (5, 5)
        assert "total_value" in summary
        assert serial["name"] == "Test"
        assert "sets" in serial

    def test_sam_extract_sets(self, sample_sam_data):
        sam = SAM.from_dataframe(sample_sam_data)
        mapping = {
            "J": ["sec"],
            "I": ["labor", "capital"],
            "H": ["hh"],
        }
        sam.extract_sets(mapping)

        assert "J" in sam.sets
        assert "I" in sam.sets
        assert "H" in sam.sets
        assert sam.sets["J"] == ["sec1", "sec2"]

    def test_sam_repr(self, sample_sam_data):
        sam = SAM.from_dataframe(sample_sam_data, name="Test")
        repr_str = repr(sam)
        assert "Test" in repr_str
        assert "5x5" in repr_str


NAMES = ["farm", "home", "bank"]
PAIRS = [("J", "agr"), ("I", "agr"), ("AG", "hh")]  # a sector and a good, one name
FLOWS = np.array([[0.0, 80.0, 5.0], [70.0, 0.0, 12.0], [15.0, 2.0, 0.0]])


@pytest.mark.parametrize("accounts", [NAMES, PAIRS])
def test_a_sam_has_accounts_with_or_without_a_category(accounts):
    index = (
        pd.Index(accounts) if accounts is NAMES else pd.MultiIndex.from_tuples(accounts)
    )
    sam = SAM(data=pd.DataFrame(FLOWS, index, index))
    assert sam.data.index.tolist() == accounts
    assert sam.sets["AC"] == accounts
    farm, home = (key if isinstance(key, tuple) else (key,) for key in accounts[:2])
    assert sam.row_keys[0] == farm
    assert sam.get_value(*farm, *home) == 80.0
    assert sam.get_value(*farm, *farm) is None
    assert sam.records[0] == ([*farm, *home], 80.0)
    assert len(sam.records) == 6
    assert GRAS().balance(sam).table.data.index.tolist() == accounts


@pytest.mark.parametrize("accounts", [NAMES, PAIRS])
@pytest.mark.parametrize("fmt", ["gdx", "excel"])
def test_a_sam_goes_to_a_file_and_comes_back(tmp_path, accounts, fmt):
    keys = [key if isinstance(key, tuple) else (key,) for key in accounts]
    sam = SAM.from_matrix(FLOWS, keys, keys)
    path = tmp_path / ("sam.gdx" if fmt == "gdx" else "sam.xlsx")
    export_sam(sam, path, output_format=fmt)
    if fmt == "gdx":
        back = SAM.from_gdx(path)
    elif accounts is NAMES:
        back = SAM.from_excel(path)
    else:
        back = parse_sam(path, "excel")
    pick = [sam.row_keys.index(key) for key in back.row_keys]
    np.testing.assert_array_equal(back.matrix, FLOWS[np.ix_(pick, pick)])


def test_the_columns_follow_the_order_of_the_rows():
    frame = pd.DataFrame(FLOWS, NAMES, NAMES)
    sam = SAM(data=frame[["bank", "farm", "home"]])
    assert sam.row_keys == sam.col_keys
    np.testing.assert_array_equal(sam.matrix, FLOWS)


def test_changing_a_sam_does_not_change_the_table_it_came_from():
    frame = pd.DataFrame(FLOWS, NAMES, NAMES)
    sam = SAM(data=frame)
    sam.matrix[0, 1] = 999.0
    assert sam.get_value("farm", "home") == 999.0
    assert frame.loc["farm", "home"] == 80.0


def test_a_table_that_is_not_a_sam_stops():
    with pytest.raises(ValueError, match="must be square"):
        SAM(data=pd.DataFrame(FLOWS[:2], NAMES[:2], NAMES))
    with pytest.raises(ValueError, match="only on one side: bank, shop"):
        SAM(data=pd.DataFrame(FLOWS, NAMES, ["farm", "home", "shop"]))
    twice = ["farm", "farm", "bank"]
    with pytest.raises(ValueError, match="repeats accounts in its rows: farm"):
        SAM(data=pd.DataFrame(FLOWS, twice, twice))
    with pytest.raises(ValueError, match="Expected 2 labels, got 4"):
        SAM(data=pd.DataFrame(FLOWS, NAMES, NAMES)).get_value(*"abcd")


def test_there_is_one_sam_class():
    assert equilibria.sam_tools.SAM is SAM
    for name in ("Sam", "SAM4D", "SAM4DLoader"):
        assert not hasattr(equilibria.babel, name)
        assert not hasattr(equilibria.sam_tools, name)

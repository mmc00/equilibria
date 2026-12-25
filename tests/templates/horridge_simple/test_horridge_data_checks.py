"""A SIMPLE base with wrong data does not load (MAR-330): one thing is broken per test, in
a copy of the HAR."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har
from equilibria.templates.horridge_simple.data import (
    DATASETS,
    load_simple,
    model_har,
    read_simple,
)

SMALL = "horridge_simple"
Headers = dict[str, HeaderArray]


@pytest.fixture
def message(tmp_path: Path) -> Callable[[Callable[[Headers], None]], str]:
    def run(edit: Callable[[Headers], None]) -> str:
        found = read_har(model_har(SMALL), select_headers=["SEC", "USE", "FACT", "SIG"])
        headers = dict(found)
        edit(headers)
        path = tmp_path / "broken.har"
        write_har(path, headers)
        with pytest.raises(ValueError) as error:
            read_simple(path, SMALL)
        assert str(path) in str(error.value)
        return str(error.value)

    return run


def put(name: str, cell: tuple[int, ...], value: float) -> Callable[[Headers], None]:
    def edit(headers: Headers) -> None:
        array = np.array(headers[name].array, dtype=np.float64)
        array[cell] = value
        headers[name] = replace(headers[name], array=array)

    return edit


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_good_bases_pass(dataset: str) -> None:
    assert load_simple(dataset).dataset == dataset


def test_a_copy_of_the_good_file_loads_the_same(tmp_path: Path) -> None:
    path = tmp_path / "copy.har"
    write_har(
        path,
        dict(read_har(model_har(SMALL), select_headers=["SEC", "USE", "FACT", "SIG"])),
    )
    np.testing.assert_array_equal(read_simple(path, SMALL).use, load_simple(SMALL).use)


def test_a_sector_out_of_balance_is_named(message) -> None:  # noqa: ANN001
    text = message(put("USE", (2, 0, 7), 99.0))  # USE(mnf, dom, Inv) was 98
    assert "mnf does not balance" in text
    assert "1 apart" in text
    assert text.count("does not balance") == 1


def test_a_wrong_cost_is_named(message) -> None:  # noqa: ANN001
    text = message(put("FACT", (1, 4), 70.0))  # FACTOR(Labor, srv) was 71
    assert "srv does not balance" in text


def test_the_limit_is_the_one_of_the_tablo(message) -> None:  # noqa: ANN001
    assert "mnf does not balance" in message(put("USE", (2, 0, 7), 98.002))


def test_a_negative_flow_is_named(message) -> None:  # noqa: ANN001
    assert "USE[mnf,dom,Inv] is negative" in message(put("USE", (2, 0, 7), -98.0))


def test_a_value_that_is_not_a_number_is_named(message) -> None:  # noqa: ANN001
    assert "SIG[agr] is not a number" in message(put("SIG", (0,), np.nan))


def test_an_exported_import_is_named(message) -> None:  # noqa: ANN001
    assert "mnf is imported and exported" in message(put("USE", (2, 1, 8), 5.0))


def test_a_missing_header_is_named(message) -> None:  # noqa: ANN001
    assert "no header FACT" in message(lambda headers: headers.pop("FACT"))


def test_sectors_in_another_order_are_named(message) -> None:  # noqa: ANN001
    def swap(headers: Headers) -> None:
        labels = [list(e) for e in headers["FACT"].set_elements]
        labels[1][0], labels[1][1] = labels[1][1], labels[1][0]
        headers["FACT"] = replace(headers["FACT"], set_elements=labels)

    assert "FACT: its IND is min, agr, mnf, rsd, srv; SIMPLE's is agr, min" in message(
        swap
    )


def test_a_sector_nobody_produces_is_named(message) -> None:  # noqa: ANN001
    def clear(headers: Headers) -> None:
        use = np.array(headers["USE"].array, dtype=np.float64)
        use[:, :, 0], use[0, 0, :] = 0.0, 0.0
        factor = np.array(headers["FACT"].array, dtype=np.float64)
        factor[:, 0] = 0.0
        headers["USE"] = replace(headers["USE"], array=use)
        headers["FACT"] = replace(headers["FACT"], array=factor)

    assert "agr has no costs" in message(clear)

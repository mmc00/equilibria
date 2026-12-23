"""gtap6's updated database (``gtap6.updated``): the next period's folder is the
source's files with the given headers replaced, and loads as a GTAP 6 base."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6.data import load_gtap6, resolve_source
from equilibria.templates.gtap6.updated import (
    VALUE_HEADERS,
    updated_headers,
    write_updated_database,
)

DS = "gtap6_3x3"


def test_replaced_headers_load_and_the_rest_is_copied(tmp_path: Path) -> None:
    source = resolve_source(DS)
    base = load_gtap6(DS)
    folder = write_updated_database(
        source, {"VDFM": 2.0 * base.vdfm, "VKB": base.vkb + 1.0}, tmp_path / "next"
    )
    new = load_gtap6(folder)
    np.testing.assert_allclose(new.vdfm, 2.0 * base.vdfm, rtol=1e-7)
    np.testing.assert_allclose(new.vkb, base.vkb + 1.0, rtol=1e-7)
    np.testing.assert_array_equal(new.vims, base.vims)
    np.testing.assert_array_equal(new.dparsum, base.dparsum)
    assert new.reg == base.reg and new.trad == base.trad
    assert set(read_har(folder / "basedata.har")) == set(
        read_har(source / "basedata.har")
    )


def test_every_value_header_is_in_basedata() -> None:
    have = set(read_har(resolve_source(DS) / "basedata.har"))
    assert set(VALUE_HEADERS) <= have


def test_unknown_header_or_cell_count_raises() -> None:
    basedata = resolve_source(DS) / "basedata.har"
    with pytest.raises(ValueError, match="no header"):
        updated_headers(basedata, {"NOPE": np.zeros(1)})
    with pytest.raises(ValueError, match="VKB"):
        updated_headers(basedata, {"VKB": np.zeros(7)})

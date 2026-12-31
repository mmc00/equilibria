"""``sigmand``, the elasticity among intermediate inputs, is ESUBC (MAR-411).

``cal.gms`` and ``gtapv7.tab`` both read it from the header ``ESBC``. It took the value of
ESUBT, and no test saw it because the two are equal in every base of the repository.
"""

import shutil

import numpy as np
import pytest

from equilibria.babel.har import read_har
from equilibria.babel.har.writer import write_har
from equilibria.gtap import load
from equilibria.sources import dataset_dir

DATASET = "gtap7_3x3"


def base_with(folder, change):
    """The 3x3 base with ``change`` applied to the headers of its ``default.prm``."""
    for name in ("basedata.har", "sets.har", "baserate.har"):
        shutil.copyfile(dataset_dir(DATASET) / name, folder / name)
    prm = read_har(dataset_dir(DATASET) / "default.prm")
    change(prm)
    write_har(folder / "default.prm", prm)
    return load(folder)


def by_cell(header):
    regions, activities = header.set_elements[1], header.set_elements[0]
    return {
        (r.strip(), a.strip()): float(header.array[ia, ir])
        for ia, a in enumerate(activities)
        for ir, r in enumerate(regions)
    }


def test_it_takes_the_value_of_esubc_in_each_cell(tmp_path):
    want = {}

    def change(prm):
        shape = prm["ESBC"].array.shape
        prm["ESBT"].array = np.full(shape, 0.5)
        values = 0.1 + 0.1 * np.arange(np.prod(shape)).reshape(shape)
        values[0, 0] = 0.0  # Leontief in one cell: a value, not missing data
        prm["ESBC"].array = values
        want.update(by_cell(prm["ESBC"]))

    el = base_with(tmp_path, change).elasticities
    assert el.sigmand == pytest.approx(want, rel=1e-6)
    assert set(el.sigmap.values()) == {0.5}


def test_without_the_header_it_takes_the_value_of_sigmap(tmp_path):
    def change(prm):
        prm["ESBT"].array = np.full(prm["ESBT"].array.shape, 0.5)
        del prm["ESBC"]

    el = base_with(tmp_path, change).elasticities
    assert set(el.sigmand.values()) == {0.5}


def test_a_negative_esubc_is_an_error(tmp_path):
    def change(prm):
        prm["ESBC"].array = np.full(prm["ESBC"].array.shape, -0.5)

    with pytest.raises(ValueError, match="ESBC"):
        base_with(tmp_path, change)

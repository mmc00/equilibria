"""GTAPCOUR's data and calibration. The expected numbers are typed from the
step-2 analysis (plans, 2026-12-04, "Cournot base values"), computed from
basedata.har, CVR, SCAL and ESBD by a separate script, not by this code."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from equilibria.templates.gtap6.calibration import calibrate as calibrate_gtap6
from equilibria.templates.gtapcour.calibration import calibrate
from equilibria.templates.gtapcour.data import load_gtapcour

OLIG = ("mtp", "vof", "drp", "sgp", "ofp", "btp", "txt", "wal", "wdp", "pap",
        "chm", "mmp", "mvt", "lmn", "omn")  # fmt: skip
NOLI = ("grn", "vfn", "osd", "sgr", "pfb", "oag", "lvk", "fsh", "for", "cog",
        "mnr", "utl", "srv", "CGDS")  # fmt: skip
# Morocco, in OLIG order (analysis table, 4 decimals)
MOR_CV = (0.217, 0.425, 0.425, 0.489, 0.079, 0.791, 0.121, 0.043, 0.324, 0.222,
          0.389, 0.231, 0.287, 0.414, 0.514)  # fmt: skip
MOR_SCALE = (0.3173, 0.1872, 0.1512, 0.1174, 0.1120, 0.1120, 0.2387, 0.0119,
             0.1285, 0.2523, 0.1934, 0.0960, 0.3405, 0.1749, 0.1571)  # fmt: skip
MOR_ZETA = (0.0260, 0.2460, 0.6938, 0.7953, 0.7622, 0.8366, 0.1850, 0.6170,
            0.7346, 0.7835, 0.5108, 0.7868, 0.5419, 0.3068, 0.6974)  # fmt: skip
MOR_DELAST = (4.3118, 3.5636, 2.0412, 1.6960, 1.8084, 1.8496, 3.7711, 3.9873,
              2.2209, 1.5629, 2.3698, 1.9809, 5.3062, 4.1886, 2.3917)  # fmt: skip
MOR_ACM = (0.7994, 0.9564, 1.0971, 1.2575, 0.9404, 1.5712, 0.8341, 0.9990,
           1.0375, 0.9307, 1.0025, 1.0329, 0.7886, 0.9445, 1.1008)  # fmt: skip
MOR_MCM = (1.0530, 1.1354, 1.2630, 1.4051, 1.0457, 1.7472, 1.0331, 1.0109,
           1.1708, 1.1656, 1.1964, 1.1320, 1.0572, 1.1097, 1.2737)  # fmt: skip
MOR_TO = (0.99998, 0.99988, 0.99968, 0.99984, 0.99970, 0.99869, 1.00000,
          0.99991, 0.99981, 1.00020, 1.00002, 0.99970, 1.00085, 1.00003,
          0.99994)  # fmt: skip


@pytest.fixture(scope="module")
def data():  # noqa: ANN201
    return load_gtapcour("gtapcour_28x3")


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


def test_sets(data) -> None:  # noqa: ANN001
    assert data.olig == OLIG
    assert data.noli_sect == NOLI
    assert data.base.reg == ("MOR", "EU", "ROW")
    assert data.sets()["OLIG_COMM"] == OLIG


def test_cournot_headers(data) -> None:  # noqa: ANN001
    assert data.cvr.shape == data.scal.shape == (15, 3)
    np.testing.assert_allclose(data.cvr[:, 0], MOR_CV, atol=1e-6)
    np.testing.assert_allclose(data.scal[:, 0], MOR_SCALE, atol=5e-5)


def test_morocco_base_point(cal) -> None:  # noqa: ANN001
    b = cal.base
    np.testing.assert_allclose(b["ZETA"][:, 0], MOR_ZETA, atol=5e-5)
    np.testing.assert_allclose(b["DELAST"][:, 0], MOR_DELAST, atol=5e-5)
    np.testing.assert_allclose(b["AC_MARKUP"][:, 0], MOR_ACM, atol=5e-5)
    np.testing.assert_allclose(b["MC_MARKUP"][:, 0], MOR_MCM, atol=5e-5)


def test_eu_and_row_are_at_zero_profits(cal) -> None:  # noqa: ANN001
    # analysis: AC_MARKUP = 1 within 5.9e-7 (EU) and 2.5e-7 (ROW)
    assert np.abs(cal.base["AC_MARKUP"][:, 1:] - 1).max() < 1e-6


def test_output_tax_on_oligopolies(data, cal) -> None:  # noqa: ANN001
    """Morocco: TO0 = AC_MARKUP0 VOA/VOM (the apparent tax is the markup);
    every other cell keeps gtap6's TO0 = VOA/VOM."""
    nsav = cal.sets["NSAV"]
    oi = [nsav.index(i) for i in OLIG]
    np.testing.assert_allclose(cal.base["TO"][oi, 0], MOR_TO, atol=6e-6)
    plain = np.asarray(calibrate_gtap6(data.base).base["TO"])
    keep = np.ones(plain.shape, dtype=bool)
    keep[oi, :] = False
    np.testing.assert_array_equal(cal.base["TO"][keep], plain[keep])
    # EU and ROW oligopolies: AC_MARKUP0 is 1 to 6e-7, so TO0 = VOA/VOM there
    np.testing.assert_allclose(cal.base["TO"][oi, 1:], plain[oi, 1:], rtol=1e-6)


def test_base_tax_ratio(cal) -> None:  # noqa: ANN001
    # TTAX/Y at base per region: a regression value, printed once by this code
    # (no independent source; the row's check is the tr runs' del_ttaxr parity)
    assert cal.values["ttaxr0"] == pytest.approx([0.10847687, 0.11542083, 0.08162513],
                                                 rel=1e-6)  # fmt: skip


def test_delast_uses_esubd_only(data, cal) -> None:  # noqa: ANN001
    """E_DELAST reads ESUBD only, as GEMPACK does when ESUBD differs from
    ESUBM (the TABLO assumes them equal but does not check; maintainer,
    2026-12-06): a different ESUBM calibrates to the same DELAST."""
    other = calibrate(dataclasses.replace(data, esubm=data.esubm * 1.1))
    assert np.array_equal(
        np.asarray(other.base["DELAST"]), np.asarray(cal.base["DELAST"])
    )


def test_esubt_not_zero_raises(data) -> None:  # noqa: ANN001
    esubt = data.esubt.copy()
    esubt[data.base.prod.index("mtp")] = 0.5
    with pytest.raises(ValueError, match="ESUBT = 0"):
        calibrate(dataclasses.replace(data, esubt=esubt))

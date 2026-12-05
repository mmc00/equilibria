"""RLFULL headers: real arrays with no set information (MAR-274).

Old GEMPACK files write them: RunGTAP 3.75's TP14 basedata.har (SCAL, CVRT) and
IRTSPROF default.prm (OLIG). The block is REFULL's without the set descriptor and
the set element records: meta (its tail holds the 7 dims), dim summary, dim
metadata, data. The records below copy the layout of TP14's SCAL (3 x 2).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from equilibria.babel.har import read_har
from equilibria.babel.har.wire import write_record

PAD = b"    "


def _header(name: str, dims: tuple[int, ...], values: list[float]) -> list[bytes]:
    dims7 = (*dims, *(1,) * (7 - len(dims)))
    meta = (
        PAD
        + b"RLFULL"
        + b"A real array with no sets".ljust(70)
        + struct.pack("<8i", 7, *dims7)
    )
    summary = PAD + struct.pack("<9i", 3, 7, *dims7)
    dim_meta = PAD + struct.pack(
        "<15i", 2, 1, *dims7, *(1,) * 6
    )  # as GEMPACK writes it
    data = PAD + struct.pack("<i", 1) + struct.pack(f"<{len(values)}f", *values)
    return [name.ljust(4).encode(), meta, summary, dim_meta, data]


def _write(path: Path, headers: list[list[bytes]]) -> None:
    out = bytearray()
    for records in headers:
        for rec in records:
            write_record(out, rec)
    path.write_bytes(bytes(out))


def test_rlfull_2d_in_fortran_order(tmp_path: Path) -> None:
    f = tmp_path / "rl.har"
    # column-major: (0,0), (1,0), (2,0), (0,1), (1,1), (2,1)
    _write(f, [_header("SCAL", (3, 2), [0.0, 0.25, 0.0, 0.5, 0.0, 0.75])])
    h = read_har(f)["SCAL"]
    assert h.array.shape == (3, 2)
    np.testing.assert_array_equal(h.array, [[0.0, 0.5], [0.25, 0.0], [0.0, 0.75]])
    assert h.set_names == [] and h.long_name == "A real array with no sets"


def test_rlfull_1d_then_the_next_header(tmp_path: Path) -> None:
    f = tmp_path / "rl.har"
    olig = [0.0] * 11 + [1.0] * 15 + [0.0, 0.0]  # IRTSPROF's OLIG: 28 goods
    _write(
        f, [_header("OLIG", (28,), olig), _header("CVRT", (3, 2), [1, 2, 3, 4, 5, 6])]
    )
    har = read_har(f)
    np.testing.assert_array_equal(har["OLIG"].array, olig)
    assert har["OLIG"].array.shape == (28,)
    np.testing.assert_array_equal(har["CVRT"].array, [[1, 4], [2, 5], [3, 6]])

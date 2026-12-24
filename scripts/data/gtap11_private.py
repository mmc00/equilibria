"""The private copy of the GTAP 11 files that the GTAP 10A swap replaced (MAR-359).

GTAP 11 is licensed, so its files are neither in the repository nor in its history.
The checks that compare against them read a private folder instead, which mirrors
the repository's paths (``data/gtap7/gtap7_3x3/basedata.har``...):
``$EQUILIBRIA_GTAP11_DIR``, or ``~/datos/gtap11_before_swap``.

Without the folder those checks skip, in CI and in anybody else's clone. On the
maintainer's machine (the variable is set, or the GTAP aggregations are in
``~/datos/gtap10_aggs``) a missing copy is an error: a guard that skips there would
protect nothing, and nobody would notice.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ENV = "EQUILIBRIA_GTAP11_DIR"
DATOS = Path.home() / "datos"
# A wrong copy (a GTAP 10A base, say) would leave the scan with nothing to look for.
BASES_SHA256 = {
    "gtap6_3x3": "eaed8ca52d02de21cd693c1c78cf28058574c66846eebb33a28936791d661a96",
    "gtap6_3x4": "548048f9ddf7ce097c0f18c712b49e0540d14a699e124efd183d58aebf138f20",
    "gtap6_5x5": "83ddcc8e6f346c5e892bcbe727134cd4309c1e82da76a33315e7bf20fe9f11c8",
    "gtap6_10x7": "e3a9978ff23b307ea9ccc4d40bed372342f1da7ce729ec67b57526e249f26b57",
    "gtap6_15x10": "a66482d67e1a170e00b7216287a951d71fbbcdc546d78b196e076b405e218b9e",
    "gtap6_20x41": "c42e55aac10e0096f722d5050f5389b37dc1d2143011d9f7553e8b44245f49c9",
    "gtap7_3x3": "0229b829abc87611c97897b672aea03a6ab56581e31ec7b2fc9c4e9a1f349870",
    "gtap7_3x4": "f85dd979418b55f314bfc58a38a8f831bb592a76fda8ed1adc6ede9dfafdae20",
    "gtap7_5x5": "1bc5fdada69d539d5a4846082b97729f0f2c402328400a6e530d437d6dbd3d66",
    "gtap7_10x7": "628bc67fdbcfdbbc7c6ecf0f1f51549f593ab72bc6f8f611266a894172248945",
    "gtap7_15x10": "979b94b12ecffbb62d0bc4b818a6d08a94d9bc827e62731738f0e95eb745c135",
    "gtap7_20x41": "b3fde39c79155ba7c2c89cc2a277298e9c36b68257e3fda544d7dc881e512f1d",
}


class NotAvailable(Exception):
    """No private copy, on a machine that is not expected to have one."""


def root() -> Path:
    """The private folder. ``NotAvailable`` where none is expected,
    ``FileNotFoundError`` where one is."""
    named = os.environ.get(ENV)
    folder = Path(named).expanduser() if named else DATOS / "gtap11_before_swap"
    if folder.is_dir():
        return folder
    if named or (DATOS / "gtap10_aggs").is_dir():
        raise FileNotFoundError(
            f"no private GTAP 11 copy in {folder}: restore it from the backup, or set {ENV}"
        )
    raise NotAvailable(f"no private GTAP 11 copy in {folder} (licensed data)")


def base(dataset: str) -> Path:
    """The GTAP 11 ``basedata.har`` of ``dataset``, checked against its sha256."""
    path = root() / "data" / dataset.split("_")[0] / dataset / "basedata.har"
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != BASES_SHA256[dataset]:
        raise ValueError(f"{path} is not the GTAP 11 base of {dataset}: sha256 {got}")
    return path

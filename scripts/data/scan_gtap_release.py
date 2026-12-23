"""Find GTAP 11 content left for datasets swapped to GTAP 10A (MAR-326, design D8).

``scan(root, datasets)`` lists, for each dataset name (``gtap6_3x3``...):

- every HAR/PRM file under ``root`` whose path names the dataset and whose ``DREL``
  header is not ``v10A_2014_Jan2020``; a HAR with no DREL (a result: updated.har,
  sl4dump.har...) is judged by its values, as below;
- every GDX or golden file (``*/golden/*``) that names the dataset, in its path or
  in its text, and holds a number found only in the GTAP 11 base: a value of the
  base the swap replaced (a private copy, ``gtap11_private.py``), or that value times 1e-6
  (the models' inScale), that the GTAP 10A base does not have, compared at 7
  significant digits. A file is listed when its distinct such numbers (hits) exceed
  its hits on a control set by at least ``MIN_HITS`` and by ``NOISE_K`` times the
  square root of the control hits (their chance noise): the control is the same
  old-only numbers moved by the fixed factor ``CONTROL_SHIFT`` (and, like them,
  left out where either base has them). New data repeats old numbers by chance
  about as often as it meets the control, so the margin measures what chance does
  not explain, in a small file as in a large one.

The files are the ones git tracks under ``root`` (every file when ``root`` is not a
git work tree). Each finding is one line, ``<path>: <why>``.

    uv run python scripts/data/scan_gtap_release.py gtap6_3x3 gtap7_3x3
"""

from __future__ import annotations

import gzip
import math
import re
import subprocess
import sys
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gtap11_private  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RELEASE = "v10A_2014_Jan2020"
INSCALE = 1e-6
# New data repeats an old number at 7 digits by chance, more often in a larger file
# (one per file on 3x4, MAR-354; 3 to 8 per file on 10x7, MAR-356; 31 to 40 in a
# 15x10 GAMS out.gdx of ~112,000 numbers, which meets 46 to 74 numbers of shifted
# control sets, MAR-357), while a GTAP 11 file holds many (91 and more on 3x4, 8061
# in a 10x7 out.gdx, 19,795 in a 15x10 one). A file counts when its hits exceed its
# control hits by at least MIN_HITS (a small file meets no control number, so there
# it is a plain floor; a partial leftover in a large file still stands out).
MIN_HITS = 30
# The margin a large file needs grows with the noise of its control count, about
# sqrt(control) (Poisson). Measured on five shifted control sets (x1.0000037,
# 1.0000113, 0.9999931, 1.0000071, 0.9999957; MAR-358): every GTAP 10A file of
# 3x3..20x41 with 25 or more control hits stays at margin / sqrt(control) <= 2.84
# (the 20x41 NLP out.gdx: margins 75 to 191 over 4,538 to 4,654 control hits;
# baserate.har 19 to 49 over 303 to 333), while GTAP 11 leftovers stand at 32 and
# more on 10x7, 430 and more on 15x10 and about 2,400 in a 20x41 out.gdx (margin
# ~165,000). NOISE_K = 6 keeps chance about twice under the bar.
NOISE_K = 6.0
CONTROL_SHIFT = 1.0000037  # moves a number off its 7-digit key, deterministically
# A number in a golden's text, with or without a decimal point or an exponent
# ("1234", "1.5", "2e-06"), but not the digits inside a name or a hash ("gtap7_3x3",
# "e8bff2e5"): no letter, digit, "_" or "." right before or after it.
_NUMBER = re.compile(rb"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")


def _key(x: float) -> float | None:
    """A number at 7 significant digits; None for 0, NaN or inf."""
    if not math.isfinite(x) or abs(x) < 1e-12:
        return None
    return float(f"{x:.6e}")


def _har_numbers(path: Path) -> list[float]:
    from equilibria.babel.har.reader import read_har

    out: list[float] = []
    for h in read_har(str(path)).values():
        a = np.asarray(h.array)
        if a.dtype.kind == "f":
            out += a.astype(float).ravel().tolist()
    return out


def _keys(values: Iterable[float], floor: float = 0.0) -> set[float]:
    out = set()
    for x in values:
        if abs(x) >= floor:
            for y in (x, x * INSCALE):
                k = _key(y)
                if k is not None:
                    out.add(k)
    return out


@cache
def _bases(dataset: str) -> tuple[frozenset[float], frozenset[float]]:
    """The keys of the GTAP 11 base of ``dataset`` (values of 1 or more) and of its
    GTAP 10A base, both with their inScale copies."""
    model = dataset.split("_")[0]
    rel = f"data/{model}/{dataset}/basedata.har"
    old = _keys(_har_numbers(gtap11_private.base(dataset)), floor=1.0)
    new = _keys(_har_numbers(REPO / rel))
    return frozenset(old), frozenset(new)


@cache
def old_only_values(dataset: str) -> frozenset[float]:
    """The numbers (and their inScale copies) of the GTAP 11 base of ``dataset`` that
    its GTAP 10A base does not have. Base values below 1 are left out: small
    numbers repeat by chance."""
    old, new = _bases(dataset)
    return old - new


@cache
def control_values(dataset: str) -> frozenset[float]:
    """The old-only numbers times ``CONTROL_SHIFT``, without the ones of either base:
    numbers no file has a reason to hold, met only by chance."""
    old, new = _bases(dataset)
    shifted = {_key(x * CONTROL_SHIFT) for x in old_only_values(dataset)}
    return frozenset(k for k in shifted if k is not None) - old - new


def required_margin(control: int) -> float:
    """The margin over the control a file needs: MIN_HITS, or NOISE_K times the
    control's chance noise when that is larger."""
    return max(MIN_HITS, NOISE_K * math.sqrt(control))


def flagged(hits: int, control: int) -> bool:
    """A file holds GTAP 11 content: more old numbers than chance gives, by
    ``required_margin``."""
    return hits - control >= required_margin(control)


def _files(root: Path) -> list[str]:
    r = subprocess.run(
        ["git", "-C", str(root), "ls-files"], capture_output=True, text=True
    )
    if r.returncode == 0 and (root / ".git").exists():
        return sorted(r.stdout.splitlines())
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def _drel(path: Path) -> str | None:
    from equilibria.babel.har.reader import read_har

    h = read_har(str(path))
    if "DREL" not in h:
        return None
    return " ".join(str(x).strip() for x in np.asarray(h["DREL"].array).ravel())


def _gdx_numbers(path: Path) -> list[float]:
    from equilibria.babel.gdx.reader import (
        get_parameters,
        get_variables,
        read_gdx,
        read_parameter_values,
        read_variable_values,
    )

    d = read_gdx(str(path))
    out: list[float] = []
    for s in get_parameters(d):
        out += [float(v) for v in read_parameter_values(d, s["name"]).values()]
    for s in get_variables(d):
        out += [float(r["level"]) for r in read_variable_values(d, s["name"]).values()]
    return out


def _golden(path: Path) -> tuple[bytes, list[float]]:
    """The text of a golden (for the dataset name) and its numbers."""
    if path.suffix == ".npz":
        z = np.load(path)
        nums = [
            float(x)
            for k in z.files
            if z[k].dtype.kind == "f"
            for x in np.asarray(z[k]).ravel()
        ]
        return b"", nums
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return raw, [float(m) for m in _NUMBER.findall(raw)]


def scan(root: Path, datasets: Iterable[str]) -> list[str]:
    root = Path(root)
    found: list[str] = []
    files = _files(root)
    for ds in datasets:
        old = old_only_values(ds)
        control = control_values(ds)
        name = ds.encode()
        for rel in files:
            path = root / rel
            if ds in rel and path.suffix in (".har", ".prm"):
                drel = _drel(path)
                if drel is not None:
                    if drel != RELEASE:
                        found.append(f"{rel}: DREL {drel}")
                    continue
                nums = _har_numbers(path)  # a result file: judged by its values
            elif path.suffix == ".gdx" and ds in rel:
                nums = _gdx_numbers(path)
            elif "/golden/" in f"/{rel}" and not rel.endswith(".gitkeep"):
                text, nums = _golden(path)
                if ds not in rel and name not in text:
                    continue
            else:
                continue
            keys = {k for k in map(_key, nums) if k is not None}
            hits, chance = keys & old, len(keys & control)
            if flagged(len(hits), chance):
                found.append(
                    f"{rel}: {len(hits)} numbers of the GTAP 11 {ds} base, "
                    f"{chance} of the control (e.g. {sorted(hits)[0]!r})"
                )
    return found


def gtap11_releases(root: Path) -> list[str]:
    """Every HAR/PRM file under ``root``, of any dataset, whose DREL header names a
    GTAP 11 release. Needs no private copy, so CI runs it."""
    root = Path(root)
    found = []
    for rel in _files(root):
        if rel.endswith((".har", ".prm")):
            drel = _drel(root / rel)
            if drel is not None and "v11" in drel:
                found.append(f"{rel}: DREL {drel}")
    return found


def main(argv: list[str]) -> int:
    found = scan(REPO, argv or ["gtap6_3x3", "gtap7_3x3"])
    for line in found:
        print(line)
    print(f"{len(found)} files with GTAP 11 content")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

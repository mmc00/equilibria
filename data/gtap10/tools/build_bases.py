"""The repository's GTAP 6 and GTAP 7 bases from one GTAPAgg2 output folder (MAR-326).

``runagg_vm_job.py`` leaves, per size, GTAPAgg2's GTAP 6 files and a ``GTAPv7/``
folder (GTAP 10A, 2014). This writes what the templates read:

- gtap6: ``sets.har``, ``basedata.har``, ``baserate.har`` as GTAPAgg2 wrote them,
  and ``default.prm`` with ``ESBM = 2 * ESBD`` (design D3: RunGTAP's GTAP 6.2
  program, CORRSENS, computes ESUBM as twice ESUBD, so the data must say the same);
- gtap7: ``GTAPv7/``'s ``sets.har``, ``basedata.har`` and ``default.prm``
  unchanged, ``baserate.har`` computed from ``basedata.har`` (GTAPAgg2 writes no
  v7 one; ``v7_baserate``), and ``v7_consolidated.gdx`` for the GAMS model
  (``data/gtap7/gams/tools/har_to_consolidated.py``).

Every file drops the XX* headers (RunGTAP's programs stop on them) and writes an
integer header 2-D with no set names, as GTAPAgg2 does. The command line builds
both bases in a temporary folder and copies them to ``--gtap6``/``--gtap7`` only
when saving and investment balance (``MAX_SI_GAP``): a base that fails leaves the
repository's files as they were.

    uv run python data/gtap10/tools/build_bases.py <raw size folder> \
        --gtap6 data/gtap6/gtap6_3x3 --gtap7 data/gtap7/gtap7_3x3
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "gtap7" / "gams" / "tools"))
import har_to_consolidated  # noqa: E402  # ty: ignore[import-not-found]

V6_FILES = ("sets.har", "basedata.har", "baserate.har")
V7_FILES = ("sets.har", "basedata.har", "default.prm")
# what build() writes in each model's folder
GTAP6_OUT = (*V6_FILES, "default.prm")
GTAP7_OUT = (*V7_FILES, "baserate.har", "v7_consolidated.gdx")
# |sum SAVE - sum (investment - VDEP)| / sum SAVE a base may have
MAX_SI_GAP = 1e-6

# v7 tax rates, percent: header -> (purchasers' value, basic value), as in
# GTAP's gtpvewv7.tab (checked against the GTAP 11 base, tests/data/test_gtap10_bases.py)
V7_RATES = {
    "rTO": ("MAKB", "MAKS"),
    "rTIN": ("EVFB", "EVOS"),
    "rTFE": ("EVFP", "EVFB"),
    "rTPD": ("VDPP", "VDPB"),
    "rTPM": ("VMPP", "VMPB"),
    "rTGD": ("VDGP", "VDGB"),
    "rTGM": ("VMGP", "VMGB"),
    "rTID": ("VDIP", "VDIB"),
    "rTIM": ("VMIP", "VMIB"),
    "rTFD": ("VDFP", "VDFB"),
    "rTFM": ("VMFP", "VMFB"),
    "rTXS": ("VFOB", "VXSB"),
    "rTMS": ("VMSB", "VCIF"),
}


def clean(headers: dict[str, HeaderArray]) -> dict[str, HeaderArray]:
    """No XX* header; every integer header 2-D with no set names."""
    out = {}
    for key, h in headers.items():
        if key.startswith("XX"):
            continue
        a = np.asarray(h.array)
        if a.dtype.kind == "i" and (a.ndim != 2 or h.set_names):
            h = dataclasses.replace(
                h, array=a.reshape(a.shape[0] if a.ndim else 1, -1),
                set_names=[], set_elements=[],
            )  # fmt: skip
        out[key] = h
    return out


def check_slug(prm: dict[str, HeaderArray], sets: dict[str, HeaderArray]) -> None:
    """SLUG must be 1 for every sluggish (ENDS) or sector-specific (ENDF)
    endowment and 0 for the others: GTAP 6 models a specific factor as sluggish."""
    endw = [str(e).strip() for e in sets["H6"].array]
    slow = {
        str(e).strip() for h in ("ENDS", "ENDF") if h in sets for e in sets[h].array
    }
    slug = np.ravel(prm["SLUG"].array)
    wrong = [e for e, s in zip(endw, slug, strict=True) if bool(s) != (e in slow)]
    if wrong:
        raise ValueError(
            f"SLUG {slug.tolist()} does not match the sluggish and specific endowments "
            f"{sorted(slow)}: {wrong} (re-run runagg with make_maphar's maphar.dat)"
        )


def gtap6_prm(prm: dict[str, HeaderArray]) -> dict[str, HeaderArray]:
    """``default.prm`` with ``ESBM = 2 * ESBD`` (D3), cleaned."""
    esbd = np.asarray(prm["ESBD"].array, dtype=np.float32)
    out = clean(prm)
    out["ESBM"] = dataclasses.replace(prm["ESBM"], array=(2 * esbd).astype(np.float32))
    return out


def v7_baserate(base: dict[str, HeaderArray], sets: dict[str, HeaderArray]) -> dict[str, HeaderArray]:  # fmt: skip
    """The GTAP 7 ``baserate.har``: ``100 * (value / base - 1)``, 0 where the base is 0."""
    del sets  # the rates carry the set information of their numerator
    out = {}
    for key, (num, den) in V7_RATES.items():
        p = np.asarray(base[num].array, dtype=np.float64)
        q = np.asarray(base[den].array, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(q != 0, 100.0 * (p / np.where(q != 0, q, 1.0) - 1.0), 0.0)
        h = base[num]
        out[key] = HeaderArray(
            name=key, coeff_name=key, long_name=f"tax rate, 100*({num}/{den}-1)",
            array=rate.astype(np.float32), set_names=list(h.set_names),
            set_elements=[list(e) for e in h.set_elements],
        )  # fmt: skip
    return out


def saving_investment_gap(gtap6: Path) -> float:
    """``|sum SAVE - sum (investment - VDEP)| / sum SAVE`` of a GTAP 6 base."""
    b = read_har(gtap6 / "basedata.har")
    prod = [str(e).strip() for e in b["VDFA"].set_elements[1]]
    k = prod.index("CGDS")
    inv = (np.asarray(b["VDFA"].array, float) + np.asarray(b["VIFA"].array, float))[
        :, k, :
    ].sum()
    save = float(np.asarray(b["SAVE"].array, float).sum())
    net = float(inv - np.asarray(b["VDEP"].array, float).sum())
    return abs(save - net) / save


def build(raw: Path, gtap6_out: Path, gtap7_out: Path) -> None:
    """Write both bases of one size from GTAPAgg2's output folder ``raw``."""
    with warnings.catch_warnings():  # GTAP writes the rate headers mixed-case (rTFD)
        warnings.filterwarnings("ignore", message="header name .* is not uppercase")
        _build(raw, gtap6_out, gtap7_out)


def _build(raw: Path, gtap6_out: Path, gtap7_out: Path) -> None:
    gtap6_out.mkdir(parents=True, exist_ok=True)
    gtap7_out.mkdir(parents=True, exist_ok=True)
    for f in V6_FILES:
        write_har(gtap6_out / f, clean(read_har(raw / f)))
    prm = read_har(raw / "default.prm")
    check_slug(prm, read_har(raw / "sets.har"))
    write_har(gtap6_out / "default.prm", gtap6_prm(prm))
    v7 = raw / "GTAPv7"
    for f in V7_FILES:
        write_har(gtap7_out / f, clean(read_har(v7 / f)))
    rates = v7_baserate(
        read_har(gtap7_out / "basedata.har"), read_har(gtap7_out / "sets.har")
    )
    write_har(gtap7_out / "baserate.har", rates)
    with tempfile.TemporaryDirectory() as tmp:
        gdx = Path(tmp) / "v7_consolidated.gdx"
        har_to_consolidated.write(gtap7_out, gdx)
        shutil.copy2(gdx, gtap7_out / "v7_consolidated.gdx")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw", type=Path, help="one GTAPAgg2 output folder (one size)")
    ap.add_argument("--gtap6", type=Path, required=True)
    ap.add_argument("--gtap7", type=Path, required=True)
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        g6, g7 = Path(tmp) / "gtap6", Path(tmp) / "gtap7"
        build(a.raw, g6, g7)
        gap = saving_investment_gap(g6)
        if gap > MAX_SI_GAP:
            print(
                f"FAILED: saving and investment differ by {gap:.2e} (relative); "
                f"{a.gtap6} and {a.gtap7} left as they were",
                file=sys.stderr,
            )
            return 1
        for src, dst, files in ((g6, a.gtap6, GTAP6_OUT), (g7, a.gtap7, GTAP7_OUT)):
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(src / f, dst / f)
    print(f"wrote {a.gtap6} and {a.gtap7}; S-I gap {gap:.1e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

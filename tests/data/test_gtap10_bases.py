"""data/gtap10/tools/build_bases.py: the repository's GTAP 6 and GTAP 7 bases from
one GTAPAgg2 output folder (MAR-326, design D1-D3).

The raw 3x3 output lives outside the repository (~/datos/gtap10_aggs/out/3x3);
the tests that need it skip without it. The v7 tax-rate formulas are checked on
the GTAP 7 base committed before the swap (git show d2548cad).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.writer import write_har
from equilibria.sources import DATA_ROOT

sys.path.insert(0, str(DATA_ROOT / "gtap10" / "tools"))
import build_bases  # noqa: E402  # ty: ignore[import-not-found]

ROOT = Path(__file__).resolve().parents[2]
RAW = Path.home() / "datos" / "gtap10_aggs" / "out" / "3x3"
OLD = "d2548cad"
needs_raw = pytest.mark.skipif(not RAW.is_dir(), reason=f"no {RAW}")


def _old_base(tmp_path: Path, files: tuple[str, ...]) -> Path:
    """gtap7_3x3 as committed at OLD, in tmp_path."""
    for f in files:
        blob = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{OLD}:data/gtap7/gtap7_3x3/{f}"],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
        (tmp_path / f).write_bytes(blob)
    return tmp_path


@needs_raw
def test_gtap6_prm_doubles_esbd() -> None:
    prm = build_bases.gtap6_prm(read_har(RAW / "default.prm"))
    esbd = np.asarray(prm["ESBD"].array, dtype=np.float32)
    assert np.array_equal(np.asarray(prm["ESBM"].array, dtype=np.float32), 2 * esbd)
    assert not [k for k in prm if k.startswith("XX")]


@needs_raw
def test_build_writes_both_models(tmp_path: Path) -> None:
    g6, g7 = tmp_path / "g6", tmp_path / "g7"
    build_bases.build(RAW, g6, g7)
    for f in ("sets.har", "basedata.har", "default.prm", "baserate.har"):
        assert (g6 / f).is_file() and (g7 / f).is_file(), f
    assert (g7 / "v7_consolidated.gdx").is_file()
    for folder in (g6, g7):
        drel = read_har(folder / "default.prm")["DREL"].array
        assert "v10A_2014_Jan2020" in " ".join(str(x) for x in np.ravel(drel))
    raw7 = read_har(RAW / "GTAPv7" / "default.prm")["ESBM"].array
    assert np.array_equal(read_har(g7 / "default.prm")["ESBM"].array, raw7)  # D3


@needs_raw
def test_no_xx_headers_and_ints_are_2d(tmp_path: Path) -> None:
    g6, g7 = tmp_path / "g6", tmp_path / "g7"
    build_bases.build(RAW, g6, g7)
    for har in [
        *g6.glob("*.har"),
        *g6.glob("*.prm"),
        *g7.glob("*.har"),
        *g7.glob("*.prm"),
    ]:
        for key, h in read_har(har).items():
            assert not key.startswith("XX"), (har.name, key)
            a = np.asarray(h.array)
            if a.dtype.kind == "i":
                assert a.ndim == 2 and not h.set_names, (har.name, key, a.shape)


@needs_raw
def test_base_balances(tmp_path: Path) -> None:
    from equilibria.templates.gtap6.data import load_gtap6

    g6, g7 = tmp_path / "g6", tmp_path / "g7"
    build_bases.build(RAW, g6, g7)
    d = load_gtap6(g6)
    assert d is not None
    assert build_bases.saving_investment_gap(g6) < 1e-6


def test_v7_baserate_matches_old_base(tmp_path: Path) -> None:
    old = _old_base(tmp_path, ("basedata.har", "sets.har", "baserate.har"))
    ours = build_bases.v7_baserate(
        read_har(old / "basedata.har"), read_har(old / "sets.har")
    )
    ref = read_har(old / "baserate.har")
    for key in ("rTFD", "rTFM", "rTIN", "rTMS", "rTXS", "rTO", "rTFE"):
        x = np.asarray(ours[key].array, dtype=np.float64)
        y = np.asarray(ref[key].array, dtype=np.float64)
        assert x.shape == y.shape, key
        assert float(np.max(np.abs(x - y))) < 1e-5, key


def test_v7_baserate_round_trips(tmp_path: Path) -> None:
    old = _old_base(tmp_path, ("basedata.har", "sets.har"))
    rates = build_bases.v7_baserate(
        read_har(old / "basedata.har"), read_har(old / "sets.har")
    )
    write_har(tmp_path / "baserate.har", rates)
    assert set(read_har(tmp_path / "baserate.har")) == set(rates)


G10 = Path.home() / "datos" / "gtap10_aggs"
PKG_2014 = (
    G10 / "pkg_2014"
)  # default.agg and sets.har of GTAP10A_GTAP_AY.pkg, year 2014
needs_pkg = pytest.mark.skipif(not PKG_2014.is_dir(), reason=f"no {PKG_2014}")


@needs_pkg
def test_make_agg_writes_the_committed_agg_files(tmp_path: Path) -> None:
    import make_agg  # ty: ignore[import-not-found]

    make_agg.main([str(PKG_2014 / "default.agg"), str(tmp_path)])
    committed = sorted((DATA_ROOT / "gtap10").glob("gtap10_*.agg"))
    assert len(committed) == 6
    for f in committed:
        assert (tmp_path / f.name).read_bytes() == f.read_bytes(), f.name


@needs_pkg
def test_make_maphar_matches_the_run(tmp_path: Path) -> None:
    import make_maphar  # ty: ignore[import-not-found]

    out = tmp_path / "maphar.dat"
    make_maphar.main(
        [
            str(DATA_ROOT / "gtap10" / "gtap10_3x3.agg"),
            str(PKG_2014 / "sets.har"),
            str(out),
        ]
    )
    ours, ref = read_har(out), read_har(G10 / "maphar" / "maphar_3x3.dat")
    assert set(ours) == set(ref)
    for k in ref:
        assert np.array_equal(np.asarray(ours[k].array), np.asarray(ref[k].array)), k


def _fake_vm(monkeypatch, tmp_path: Path, console: str, files: list[str]) -> Path:
    """runagg_vm_job with ssh/scp replaced: the VM 'returns' ``files`` and ``console``."""
    import runagg_vm_job  # ty: ignore[import-not-found]

    vm = tmp_path / "vm"
    (vm / "GTAPv7").mkdir(parents=True)
    (vm / "run.txt").write_text(console)
    for f in files:
        (vm / f).write_bytes(b"x")

    monkeypatch.setattr(runagg_vm_job, "_ssh", lambda host, script: 0)

    def scp_back(src: str, dst: str) -> bool:
        p = vm / src
        if not p.is_file():
            return False
        Path(dst).write_bytes(p.read_bytes())
        return True

    monkeypatch.setattr(runagg_vm_job, "_put", lambda files, host, dest: None)
    monkeypatch.setattr(
        runagg_vm_job, "_get", lambda host, rel, dst, root=None: scp_back(rel, dst)
    )
    monkeypatch.setattr(
        runagg_vm_job, "_maphar", lambda agg, sets, out: out.write_bytes(b"m")
    )
    return vm


ALL_OUT = [
    *build_bases.V6_FILES,
    "default.prm",
    *[f"GTAPv7/{f}" for f in build_bases.V7_FILES],
]


def test_runagg_job_fails_without_finished_ok(monkeypatch, tmp_path: Path) -> None:
    import runagg_vm_job  # ty: ignore[import-not-found]

    _fake_vm(monkeypatch, tmp_path, "error in agghar", ALL_OUT)
    out = tmp_path / "out"
    assert runagg_vm_job.main(["--size", "3x3", "--host", "h", "--out", str(out)]) == 1
    assert not out.exists() or not any(out.rglob("*.har"))


def test_runagg_job_fails_when_an_output_is_missing(
    monkeypatch, tmp_path: Path
) -> None:
    import runagg_vm_job  # ty: ignore[import-not-found]

    _fake_vm(
        monkeypatch,
        tmp_path,
        "Finished OK",
        [f for f in ALL_OUT if f != "GTAPv7/basedata.har"],
    )
    out = tmp_path / "out"
    assert runagg_vm_job.main(["--size", "3x3", "--host", "h", "--out", str(out)]) == 1
    assert not out.exists() or not any(out.rglob("*.har"))


def test_runagg_job_copies_every_output(monkeypatch, tmp_path: Path) -> None:
    import runagg_vm_job  # ty: ignore[import-not-found]

    _fake_vm(monkeypatch, tmp_path, "Finished OK", ALL_OUT)
    out = tmp_path / "out"
    assert runagg_vm_job.main(["--size", "3x3", "--host", "h", "--out", str(out)]) == 0
    assert sorted(
        str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()
    ) == sorted([*ALL_OUT, "run.txt"])

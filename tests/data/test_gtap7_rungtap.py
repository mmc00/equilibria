"""data/gtap7_rungtap: GTAP 7 references with RunGTAP's own programs (MAR-326).

The levels6 references were solved by GEMSIM on gtapv7.tab patched with
``orig_level`` on six variables (data/gtap7/gempack/tools/make_levels_tab.py).
``orig_level`` changes no equation, so RunGTAP's gtapv7.exe gives the same
percent changes, and the six levels follow from them (design D5):
``post = pre * (1 + pct / 100)``, ``pre`` from the data (the LEVB oracle).
The check runs on the GTAP 11 run recorded before the swap (a private copy,
conftest.py's gtap11_root).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT

ROOT = Path(__file__).resolve().parents[2]
OLD_DS = "data/gtap7/gtap7_3x3"


def _load(path: Path, key: str):
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


job = _load(DATA_ROOT / "gtap7_rungtap" / "tools" / "vm_job.py", "gtap7_rungtap_vm_job")
oracle = _load(
    ROOT / "tests" / "compare" / "oracles" / "levb_six_vars.py", "levb_six_vars"
)


@pytest.fixture
def _old(gtap11_root: Path, tmp_path: Path) -> Callable[[str], Path]:
    """Copies a file of the old gtap7_3x3 to tmp_path."""

    def copy(rel: str) -> Path:
        out = tmp_path / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((gtap11_root / OLD_DS / rel).read_bytes())
        return out

    return copy


@pytest.fixture
def old_records(gtap11_root: Path, tmp_path: Path, monkeypatch) -> str:
    """A commit with the old gtap7_3x3 records, in a repository of its own:
    regenerate.py reads them with git."""
    for src in (gtap11_root / OLD_DS).glob("*/source.yaml"):
        out = tmp_path / OLD_DS / src.parent.name / src.name
        out.parent.mkdir(parents=True)
        out.write_bytes(src.read_bytes())
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["commit", "-q", "--no-verify", "-m", "old"],
    ):
        subprocess.run([*git, *args], check=True)
    monkeypatch.setattr(reg, "ROOT", tmp_path)
    return "HEAD"


def _by_name(har: dict, prefix: str = "") -> dict[str, np.ndarray]:
    out = {}
    for key, h in har.items():
        words = str(h.long_name).split()
        if prefix and key.startswith(prefix):
            out[words[1]] = np.asarray(h.array, dtype=float)
        elif not prefix and key.isdigit():
            out[words[0]] = np.asarray(h.array, dtype=float)
    return out


def test_levels6_formula() -> None:
    out = job.levels6({"y": np.array([100.0, 50.0])}, {"y": np.array([10.0, -2.0])})
    np.testing.assert_allclose(out["y"], [110.0, 49.0])


def test_levels6_reproduces_the_gemsim_run(_old, tmp_path, monkeypatch) -> None:
    """D5 on the recorded GTAP 11 run: gtapv7.exe's percent changes (the
    gempack_ matrix run) and the oracle's pre levels give GEMSIM's levels6."""
    for f in ("basedata.har", "sets.har", "default.prm"):
        _old(f)
    levels = read_har(_old("gemsim_levels6_tm10_s8-16-32_capflex/sl4levels.har"))
    dump = read_har(_old("gempack_tm10_s8-16-32_capflex/sl4dump.har"))
    monkeypatch.setattr(oracle, "dataset_dir", lambda name: tmp_path)
    pre_data = oracle.levb("gtap7_3x3")
    pre_rec, post_rec, pct = _by_name(levels, "B"), _by_name(levels), _by_name(dump)
    for v in ("y", "qinv", "rore"):  # the oracle's levels are the recorded LEVB
        np.testing.assert_allclose(list(pre_data[v].values()), pre_rec[v], rtol=1e-6)
    pre = {v: pre_rec[v] for v in job.LEVELS6}
    ours = job.levels6(pre, {v: pct[v] for v in job.LEVELS6})
    for v in job.LEVELS6:
        np.testing.assert_allclose(ours[v], post_rec[v], rtol=2e-7, err_msg=v)


def test_pre_levels_of_the_price_indices_are_one(_old, tmp_path) -> None:
    levels = read_har(_old("gemsim_levels6_tm10_s8-16-32_capflex/sl4levels.har"))
    pre = _by_name(levels, "B")
    for v in ("pinv", "pva", "pe"):
        np.testing.assert_array_equal(pre[v], np.ones_like(pre[v]))


@pytest.mark.parametrize("missing", ["sl4dump.har", "updated.har"])
def test_job_fails_without_an_output(monkeypatch, tmp_path, missing) -> None:
    """Completed console, one output missing: nothing is written to --out."""
    names = {"tm10.sl4", "updated_tm10.har", "sl4dump.har", "decomp.har", "tm10.cmf",
             "solve_console.txt", "sltoht_console.txt"}  # fmt: skip
    gone = {"sl4dump.har": "sl4dump.har", "updated.har": "updated_tm10.har"}[missing]
    monkeypatch.setattr(job, "_ssh", lambda host, script: (0, "host: x"))
    monkeypatch.setattr(job, "_put", lambda files, host, dest: None)

    def get(host: str, src: str, dst: Path) -> bool:
        name = src.rsplit("/", 1)[-1]
        if name not in names - {gone}:
            return False
        body = (
            b"(The program has completed without error.)" if "console" in name else b"x"
        )
        dst.write_bytes(body)
        return True

    monkeypatch.setattr(job, "_get", get)

    def prepare(a, run_root: Path) -> tuple[Path, str]:
        run_root.mkdir(parents=True)
        return run_root, "tm10"

    monkeypatch.setattr(job, "_prepare", prepare)
    out = tmp_path / "out"
    rc = job.main(["matrix", "--dataset", "gtap7_3x3", "--host", "h", "--shock-pct", "10",
                   "--steps", "8 16 32", "--rordelta", "1", "--out", str(out)])  # fmt: skip
    assert rc == 1
    assert not out.exists() or not any(out.iterdir())


def test_job_writes_every_output_with_the_work_path_redacted(
    monkeypatch, tmp_path
) -> None:
    names = {"tm10.sl4", "updated_tm10.har", "sl4dump.har", "decomp.har", "tm10.cmf",
             "solve_console.txt", "sltoht_console.txt"}  # fmt: skip
    work = "C:\\rungtap375\\work\\equilibria\\gtap7\\gtap7_3x3"
    monkeypatch.setattr(job, "_ssh", lambda host, script: (0, "host: x"))
    monkeypatch.setattr(job, "_put", lambda files, host, dest: None)

    def get(host: str, src: str, dst: Path) -> bool:
        name = src.rsplit("/", 1)[-1]
        if name not in names:
            return False
        if "console" in name:
            body = f"in {work}\n(The program has completed without error.)".encode(
                "utf-16"
            )
        else:
            body = b"x"
        dst.write_bytes(body)
        return True

    def prepare(a, run_root: Path) -> tuple[Path, str]:
        run_root.mkdir(parents=True)
        return run_root, "tm10"

    monkeypatch.setattr(job, "_get", get)
    monkeypatch.setattr(job, "_prepare", prepare)
    out = tmp_path / "out"
    rc = job.main(["matrix", "--dataset", "gtap7_3x3", "--host", "h", "--rordelta", "1",
                   "--out", str(out)])  # fmt: skip
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["updated.har", "decomp.har", "sl4dump.har", "run.cmf", "solve_console.txt",
         "sltoht_console.txt", "vm.txt"])  # fmt: skip
    text = (out / "solve_console.txt").read_text(encoding="utf-8")
    assert "<work>" in text and work not in text


def test_levb6_is_the_oracle_and_ones(_old, tmp_path, monkeypatch) -> None:
    """Pre levels of the six from the data: y, qinv, rore as the oracle (GEMSIM's
    LEVB), the price indices pinv, pva, pe at 1, each shaped as its sl4dump header."""
    for f in ("basedata.har", "sets.har", "default.prm"):
        _old(f)
    dump = _old("gempack_tm10_s8-16-32_capflex/sl4dump.har")
    monkeypatch.setattr(oracle, "dataset_dir", lambda name: tmp_path)
    want = oracle.levb("gtap7_3x3")
    pre = job.levb6(tmp_path, read_har(dump))
    for v in ("y", "qinv", "rore"):
        np.testing.assert_allclose(pre[v], list(want[v].values()), rtol=1e-12)
    pct = _by_name(read_har(dump))
    for v in ("pinv", "pva", "pe"):
        assert pre[v].shape == pct[v].shape
        np.testing.assert_array_equal(pre[v], 1.0)


def test_six_levels_rebuild_gemsim_levels6(_old, tmp_path, monkeypatch) -> None:
    """with_six + export_sl4_levels.build_levels_har on gtapv7.exe's sl4dump give
    the six variables of GEMSIM's levels6 sl4levels.har (LEVA and LEVB)."""
    sys.path.insert(0, str(DATA_ROOT / "gtap7" / "gempack" / "tools"))
    import export_sl4_levels  # ty: ignore[import-not-found]

    for f in ("basedata.har", "sets.har", "default.prm"):
        _old(f)
    dump = _old("gempack_tm10_s8-16-32_capflex/sl4dump.har")
    ref = read_har(_old("gemsim_levels6_tm10_s8-16-32_capflex/sl4levels.har"))
    levels = job.with_six({}, job.levb6(tmp_path, read_har(dump)), read_har(dump))
    out = tmp_path / "six.har"
    assert export_sl4_levels.build_levels_har(levels, dump, out) == 6
    ours = read_har(out)
    for prefix in ("", "B"):
        a, b = _by_name(ours, prefix), _by_name(ref, prefix)
        for v in job.LEVELS6:
            # GEMSIM's levels are float32 and ours start from float64 pre levels:
            # rore (~0.07) differs by up to 2 float32 ulps (2.2e-7 relative)
            np.testing.assert_allclose(a[v], b[v], rtol=5e-7, err_msg=f"{prefix}{v}")


def _vm(monkeypatch, files: set[str]):
    """vm_job with ssh/scp faked: the VM 'has' ``files`` (consoles say completed)."""
    monkeypatch.setattr(job, "_ssh", lambda host, script: (0, "host: x"))
    monkeypatch.setattr(job, "_put", lambda files, host, dest: None)

    def get(host: str, src: str, dst: Path) -> bool:
        name = src.rsplit("/", 1)[-1]
        if name not in files:
            return False
        done = "(The program has completed without error.)"
        dst.write_bytes(done.encode() if "console" in name else b"x")
        return True

    monkeypatch.setattr(job, "_get", get)

    def prepare(a, run_root: Path) -> tuple[Path, str]:
        run_root.mkdir(parents=True)
        return run_root, "tm10"

    monkeypatch.setattr(job, "_prepare", prepare)
    monkeypatch.setattr(
        job,
        "_levels_har",
        lambda a, got, six: (got / "sl4levels.har").write_bytes(b"L"),
    )


LEVEL_FILES = {"tm10.sl4", "tm10.cmf", "sl4dump.har", "tm10_levels.txt", "solve_console.txt",
               "levels_console.txt", "updated_tm10.har", "decomp.har", "sltoht_console.txt"}  # fmt: skip
LEVEL_OUT = ["levels_console.txt", "run.cmf", "sl4levels.har", "solution.sl4",
             "solve_console.txt", "vm.txt"]  # fmt: skip


@pytest.mark.parametrize("levels", ["plain", "six"])
def test_levels_job_writes_the_levels_folder(monkeypatch, tmp_path, levels) -> None:
    _vm(monkeypatch, LEVEL_FILES)
    out = tmp_path / "out"
    rc = job.main(["matrix", "--dataset", "gtap7_3x3", "--host", "h", "--rordelta", "1",
                   "--levels", levels, "--out", str(out)])  # fmt: skip
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == LEVEL_OUT


def test_levels_job_fails_without_the_levels_text(monkeypatch, tmp_path) -> None:
    _vm(monkeypatch, LEVEL_FILES - {"tm10_levels.txt"})
    out = tmp_path / "out"
    rc = job.main(["matrix", "--dataset", "gtap7_3x3", "--host", "h", "--rordelta", "1",
                   "--levels", "plain", "--out", str(out)])  # fmt: skip
    assert rc == 1 and (not out.exists() or not any(out.iterdir()))


ALTERTAX_FILES = {"altertax.sl4", "updated_altertax.har", "sl4dump.har", "decomp.har",
                  "altertax.cmf", "solve_console.txt", "sltoht_console.txt", "summary.har",
                  "volume.har", "altertax.prm", "altpar_console.txt"}  # fmt: skip


@pytest.mark.parametrize("parameters", ["rungtap", "gams"])
def test_altertax_job_writes_what_altertax_job_did(
    monkeypatch, tmp_path, parameters
) -> None:
    _vm(monkeypatch, ALTERTAX_FILES)

    def inputs(a, run_dir: Path, altpar: Path) -> None:
        (run_dir / "parameters.prm").write_bytes(b"p")
        (run_dir / "tms_rate10.shk").write_text("s")
        (run_dir / "altertax.cmf").write_text("c")

    monkeypatch.setattr(job, "_altertax_inputs", inputs)
    out = tmp_path / "out"
    rc = job.main(["altertax", "--dataset", "gtap7_3x3", "--host", "h",
                   "--parameters", parameters, "--out", str(out)])  # fmt: skip
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["altpar_console.txt", "decomp.har", "parameters.prm", "run.cmf", "sl4dump.har",
         "sltoht_console.txt", "solve_console.txt", "summary.har", "tms_rate10.shk",
         "updated.har", "volume.har", "vm.txt"])  # fmt: skip


reg = _load(
    DATA_ROOT / "gtap7_rungtap" / "tools" / "regenerate.py", "gtap7_rungtap_regenerate"
)


def test_regenerate_lists_the_gtap11_records_of_3x3(old_records) -> None:
    jobs = {j.folder: j for j in reg.jobs("gtap7_3x3", old_records)}
    assert len(jobs) == 16
    m = jobs["gempack_tm0p3_s8-16-32_capflex"]
    assert m.tool == "gempack" and m.args == ["matrix", "--shock-pct", "0.3", "--steps", "8 16 32", "--rordelta", "1"]  # fmt: skip
    six = jobs["gemsim_levels6_tm10_s8-16-32_capfix"]
    assert (
        six.tool == "gemsim"
        and six.args[-2:] == ["--levels", "six"]
        and "--rordelta" in six.args
    )
    assert six.variant["tab"] == "gtapv7_levels"
    plain = jobs["sltoht_tm10_s8-16-32_capflex"]
    assert plain.tool == "sltoht" and plain.args[-2:] == ["--levels", "plain"]
    alt = jobs["gempack_altertax-gams_tms-rate10_s8-16-32"]
    assert (
        alt.args == ["altertax", "--parameters", "gams"]
        and alt.variant["mode"] == "altertax"
    )
    assert jobs["gempack_tm10_s16_capflex"].args[4] == "16"


def test_regenerate_refuses_a_kind_it_cannot_record() -> None:
    with pytest.raises(ValueError, match="dpsaveSwap"):
        reg.job_for("gempack_tm10_s8-16-32_dpsaveswap", "gempack",
                    {"shock": 10, "steps": "8-16-32", "closure": "dpsaveSwap"})  # fmt: skip


def test_regenerate_command_records_with_write_source(old_records) -> None:
    import argparse

    j = reg.jobs("gtap7_3x3", old_records)[0]
    args = argparse.Namespace(
        host="h", rungtap="C:\\rungtap375", rungtap_zip=Path("/z.zip")
    )
    cmd = reg.command("gtap7_3x3", j, args)
    sep = cmd.index("--")
    ws, run = cmd[:sep], cmd[sep + 1 :]
    assert ws[ws.index("--tool") + 1] == j.tool
    assert ws[ws.index("--tool-version") + 1] == "rungtap-3.75"
    assert run[1].endswith("gtap7_rungtap/tools/vm_job.py") and run[2] == j.args[0]
    assert run[run.index("--out") + 1] == ws[ws.index("--folder") + 1]
    for k in j.variant:
        assert any(v.startswith(f"{k}=") for v in ws if "=" in v)

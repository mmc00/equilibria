"""data/gtap6_rungtap: GTAP 6.2 references with RunGTAP's CORRSENS program (MAR-326).

CORRSENS\\gtap.exe is GTAP 6.2 plus a sensitivity add-on. The .cmf files are
data/gtap6_shocks's (init.cmf with the shock) plus the two statements that switch
the add-on off, and the VM gets a default.prm whose add-on headers are neutral.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT
from equilibria.templates.gtap6.cmf import CORRSENS_LINES, read_run
from equilibria.templates.gtap6.data import load_gtap6

TOOLS = DATA_ROOT / "gtap6_rungtap" / "tools"


def _load(name: str):
    key = f"gtap6_rungtap_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TOOLS / f"{name}.py")
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


gen = _load("make_cmf")
job = _load("corrsens_job")
CASES = [(d, s, c) for d in gen.DATASETS for s in gen.SHOCKS for c in gen.CLOSURES]


def test_the_committed_files_are_what_make_cmf_writes() -> None:
    assert gen.main(["--check"]) == 0


@pytest.mark.parametrize(("dataset", "shock", "closure"), CASES)
def test_corrsens_lines_once_right_before_the_shock(dataset, shock, closure) -> None:
    lines = gen.cmf_text(dataset, shock, closure).split("\r\n")
    at = [i for i, ln in enumerate(lines) if ln in CORRSENS_LINES]
    assert len(at) == 2 and at[1] == at[0] + 1
    shock_at = next(i for i, ln in enumerate(lines) if ln.startswith("shock "))
    assert at[1] < shock_at


@pytest.mark.parametrize(("dataset", "shock", "closure"), CASES)
def test_read_run_accepts_the_corrsens_lines(dataset, shock, closure, tmp_path) -> None:
    data = load_gtap6(dataset)
    with_lines = tmp_path / "with.cmf"
    plain = tmp_path / "plain.cmf"
    with_lines.write_text(gen.cmf_text(dataset, shock, closure))
    plain.write_text(gen.cmf_text(dataset, shock, closure, corrsens=False))
    assert read_run(with_lines, data) == read_run(plain, data)
    assert read_run(plain, data).closure == closure


@pytest.mark.parametrize("dataset", gen.DATASETS)
def test_the_tariff_and_export_tax_cells_have_a_base_rate(dataset) -> None:
    b = read_har(DATA_ROOT / "gtap6" / dataset / "basedata.har",
                 ["VIMS", "VIWS", "VXWD", "VXMD"])  # fmt: skip
    com, reg, _ = b["VIMS"].set_elements
    i, r, s = gen.CELLS[dataset]["tariff"]
    at = (com.index(i), reg.index(r), reg.index(s))
    assert b["VIMS"].array[at] / b["VIWS"].array[at] - 1 > 0.10
    i, r, s = gen.CELLS[dataset]["exptax"]
    at = (com.index(i), reg.index(r), reg.index(s))
    # txs = +2 raises the subsidy power by 2 %: the tax stays a tax
    assert b["VXWD"].array[at] / b["VXMD"].array[at] - 1 > 0.02


@pytest.mark.parametrize(("dataset", "shock", "closure"), CASES)
def test_every_element_named_exists(dataset, shock, closure) -> None:
    sets = read_har(DATA_ROOT / "gtap6" / dataset / "sets.har")
    names = {
        e.strip() for h in ("H1", "H2", "H6", "H9") for e in sets[h].array.tolist()
    }
    text = gen.cmf_text(dataset, shock, closure)
    for ln in text.split("\r\n"):
        if ln.startswith(("shock ", "swap ")):
            for quoted in re.findall(r'"([^"]+)"', ln.split("!", 1)[0]):
                assert quoted in names, (dataset, ln)


def test_vm_prm_switches_the_add_on_off() -> None:
    prm = read_har(DATA_ROOT / "gtap6" / "gtap6_3x3" / "default.prm")
    sets = read_har(DATA_ROOT / "gtap6" / "gtap6_3x3" / "sets.har")
    out = job.vm_prm(prm, sets)
    n, nr = len(prm["ESBD"].array), len(sets["H1"].array)
    for k in ("EDUM",):
        assert np.all(out[k].array == 0) and out[k].array.shape == (n,)
    for k in ("ASHK", "ADUM"):
        assert np.all(out[k].array == 0) and out[k].array.shape == (n, nr)
    for k in ("COVE", "CHLE"):
        assert np.all(out[k].array == 0) and out[k].array.shape == (n, n)
    for k in ("COVA", "CHLA"):
        assert np.all(out[k].array == 0) and out[k].array.shape == (n * nr, n * nr)
        assert not out[k].set_names
    for k in ("VEDM", "VADM"):
        assert np.allclose(out[k].array, 1 / 6)
    assert not [k for k in out if k.startswith("XX")]
    for k in prm:  # the GTAP 6.2 headers are kept as they are
        if not k.startswith("XX"):
            assert np.array_equal(np.asarray(out[k].array), np.asarray(prm[k].array)), k


def _fake_vm(monkeypatch, tmp_path: Path, console: str, files: dict[str, bytes]):
    """corrsens_job with ssh/scp replaced: the VM 'returns' ``files``."""
    monkeypatch.setattr(job, "_ssh", lambda host, script: (0, console))
    monkeypatch.setattr(job, "_put", lambda files, host, dest: None)

    def get(host: str, src: str, dst: Path) -> bool:
        name = src.rsplit("/", 1)[-1]
        if name not in files:
            return False
        dst.write_bytes(files[name])
        return True

    monkeypatch.setattr(job, "_get", get)


ARGS = ["--dataset", "gtap6_3x3", "--experiment", "endow_std", "--host", "h"]


def test_job_fails_without_the_dump(monkeypatch, tmp_path) -> None:
    files = {"endow_std.sl4": b"s", "endow_std_data.har": b"u", "endow_std.cmf": b"c",
             "gemsim_console.txt": b"(The program has completed without error.)",
             "sltoht_console.txt": b"t"}  # fmt: skip
    _fake_vm(monkeypatch, tmp_path, "(The program has completed without error.)", files)
    out = tmp_path / "out"
    assert job.main([*ARGS, "--out", str(out)]) == 1
    assert not out.exists() or not any(out.iterdir())


def test_job_fails_when_the_program_did_not_complete(monkeypatch, tmp_path) -> None:
    files = dict.fromkeys(("endow_std.sl4", "endow_std_data.har", "sl4dump.har", "endow_std.cmf", "sltoht_console.txt"), b"x")  # fmt: skip
    files["gemsim_console.txt"] = b"Error: singular matrix"
    _fake_vm(monkeypatch, tmp_path, "", files)
    out = tmp_path / "out"
    assert job.main([*ARGS, "--out", str(out)]) == 1
    assert not out.exists() or not any(out.iterdir())


def test_regenerate_records_as_the_parity_test_reads() -> None:
    """tool gemsim and variant experiment (what gtap6.cmf.experiments and
    reference() ask for), tool version rungtap-3.75, the job is corrsens_job."""
    import argparse

    reg = _load("regenerate")
    args = argparse.Namespace(host="h", rungtap="C:\\rungtap375",
                              rungtap_zip=Path("/z/rungtap.zip"))  # fmt: skip
    cmd = reg.command("gtap6_3x3", "endow_std", args)
    sep = cmd.index("--")
    ws, job_cmd = cmd[:sep], cmd[sep + 1 :]

    def arg(name: str) -> str:
        return ws[ws.index(name) + 1]

    assert arg("--tool") == "gemsim" and arg("--tool-version") == "rungtap-3.75"
    assert arg("--variant") == 'experiment="endow_std"'
    assert arg("--folder").endswith("gtap6/gtap6_3x3/gemsim_endow_std")
    assert "tools=" in " ".join(ws) and arg("--model-file").endswith(
        "gtap6/gempack_purdue62"
    )
    assert job_cmd[1].endswith("gtap6_rungtap/tools/corrsens_job.py")
    assert job_cmd[job_cmd.index("--out") + 1] == arg("--folder")
    assert len(reg.jobs()) == 10 * len(gen.DATASETS)  # 5 shocks x 2 closures each

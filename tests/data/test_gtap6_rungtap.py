"""data/gtap6_rungtap: GTAP 6.2 references with RunGTAP's CORRSENS program (MAR-326).

CORRSENS\\gtap.exe is GTAP 6.2 plus a sensitivity add-on. Each .cmf is the Purdue
package's init.cmf with the data files, the method, the shock and (for ``unemp``) one
swap changed, plus the two statements that switch the add-on off; the VM gets a
default.prm whose add-on headers are neutral. The closure and method checks came
from the retired data/gtap6_shocks (GEMSIM on the GTAP 11 datasets, MAR-361).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT, load_source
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
MODEL = DATA_ROOT / "gtap6" / "gempack_purdue62"


def _lines(text: str) -> list[str]:
    return [ln.split("!", 1)[0].strip() for ln in text.split("\r\n")]


def _block(lines: list[str], head: str) -> list[str]:
    i = lines.index(head)
    j = next(k for k in range(i, len(lines)) if ";" in lines[k])
    return [ln for ln in lines[i + 1 : j] if ln]


def _init_closure() -> tuple[set[str], set[str], set[str]]:
    """init.cmf's exogenous names, endogenous names, and the commented-out ones."""
    raw = (MODEL / "init.cmf").read_bytes().decode("ascii").split("\r\n")
    plain = [ln.split("!", 1)[0].strip() for ln in raw]
    exo = {ln.split("(")[0] for ln in _block(plain, "exogenous")}
    endo = {ln.split("(")[0] for ln in _block(plain, "endogenous")}
    commented = {
        m.group(1)
        for ln in raw
        if (m := re.match(r"\s*!\s*(\w+)\s+(?:omitted|\w+\s+backsolved)\s*$", ln))
    }
    return exo, endo, commented


def _tab_variables() -> set[str]:
    text = (MODEL / "gtap.tab").read_bytes().decode("ascii")
    text = re.sub(r"![^!]*!", " ", text)  # TABLO comments, !< ... >! included
    text = re.sub(r"#[^#]*#", " ", text)  # labels
    return set(
        re.findall(r"(?im)^\s*Variable\b\s*(?:\([^)]*\)\s*)*([A-Za-z]\w*)", text)
    )


def _sti_condensed() -> tuple[set[str], set[str]]:
    """The variables gtap.sti omits (``o``) and backsolves (``b``)."""
    lines = [
        ln.split("!", 1)[0].strip()
        for ln in (MODEL / "gtap.sti").read_bytes().decode("ascii").split("\r\n")
    ]
    o = lines.index("o")
    omitted = set(lines[o + 1 : lines.index("", o)])
    backsolved = {lines[i + 1] for i, ln in enumerate(lines) if ln == "b"}
    return omitted, backsolved


def test_the_model_folder_is_the_package_unchanged() -> None:
    rec = load_source(MODEL)
    assert rec.kind == "model" and rec.model == "gtap6"
    assert set(rec.raw["outputs"]) == {"gtap.tab", "gtap.sti", "decomp.tab", "init.cmf"}
    assert "to confirm" in rec.raw["notes"]
    assert "GTAP Version 6.2" in (MODEL / "gtap.tab").read_text()


def test_the_closure_is_init_cmfs_on_the_tab_condensed_by_gtap_sti() -> None:
    exo, endo, commented = _init_closure()
    omitted, backsolved = _sti_condensed()
    assert len(omitted) == 9 and len(backsolved) > 50
    # what init.cmf leaves out of its lists is what gtap.sti omits or backsolves
    assert commented == omitted | backsolved
    assert not commented & (exo | endo)
    # and every variable of gtap.tab is placed
    assert _tab_variables() == exo | endo | commented
    for closure in ("std", "unemp"):
        lines = _lines(gen.cmf_text("gtap6_3x3", "tariff", closure))
        init = [ln.split("!", 1)[0].strip() for ln in
                (MODEL / "init.cmf").read_bytes().decode("ascii").split("\r\n")]  # fmt: skip
        assert _block(lines, "exogenous") == _block(init, "exogenous")
        assert _block(lines, "endogenous") == _block(init, "endogenous")
        assert "rest endogenous;" not in lines
    # the swapped and shocked variables survive condensation
    assert not {"pfactreal", "qo", "pfactwld", "tms", "txs", "aoall"} & commented


@pytest.mark.parametrize(("dataset", "shock", "closure"), CASES)
def test_method_files_and_swap(dataset, shock, closure) -> None:
    lines = _lines(gen.cmf_text(dataset, shock, closure))
    assert "method = gragg;" in lines and "steps = 2 4 6;" in lines
    assert "file gtapsets = sets.har;" in lines
    assert "file gtapparm = default.prm;" in lines
    assert "file gtapdata = basedata.har;" in lines
    assert "updated file gtapdata = <cmf>_data.har;" in lines
    assert len([ln for ln in lines if ln.startswith("shock ")]) == 1
    swaps = [ln for ln in lines if ln.startswith("swap ")]
    if closure == "std":
        assert swaps == []
    else:
        assert swaps == ['swap pfactreal("UnSkLab","EU_28") = qo("UnSkLab","EU_28");']
    verbal = [ln for ln in lines if ln.startswith("verbal description")]
    assert len(verbal) == 1 and verbal[0].count(";") == 1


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

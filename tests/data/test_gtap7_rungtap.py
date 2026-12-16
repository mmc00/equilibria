"""data/gtap7_rungtap: GTAP 7 references with RunGTAP's own programs (MAR-326).

The levels6 references were solved by GEMSIM on gtapv7.tab patched with
``orig_level`` on six variables (data/gtap7/gempack/tools/make_levels_tab.py).
``orig_level`` changes no equation, so RunGTAP's gtapv7.exe gives the same
percent changes, and the six levels follow from them (design D5):
``post = pre * (1 + pct / 100)``, ``pre`` from the data (the LEVB oracle).
The check runs on the GTAP 11 run recorded before the swap (git show d2548cad).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT

ROOT = Path(__file__).resolve().parents[2]
OLD = "d2548cad"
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


def _old(tmp: Path, rel: str) -> Path:
    blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{OLD}:{OLD_DS}/{rel}"],
                          capture_output=True, check=True).stdout  # fmt: skip
    out = tmp / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    return out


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


def test_levels6_reproduces_the_gemsim_run(tmp_path, monkeypatch) -> None:
    """D5 on the recorded GTAP 11 run: gtapv7.exe's percent changes (the
    gempack_ matrix run) and the oracle's pre levels give GEMSIM's levels6."""
    for f in ("basedata.har", "sets.har", "default.prm"):
        _old(tmp_path, f)
    levels = read_har(
        _old(tmp_path, "gemsim_levels6_tm10_s8-16-32_capflex/sl4levels.har")
    )
    dump = read_har(_old(tmp_path, "gempack_tm10_s8-16-32_capflex/sl4dump.har"))
    monkeypatch.setattr(oracle, "dataset_dir", lambda name: tmp_path)
    pre_data = oracle.levb("gtap7_3x3")
    pre_rec, post_rec, pct = _by_name(levels, "B"), _by_name(levels), _by_name(dump)
    for v in ("y", "qinv", "rore"):  # the oracle's levels are the recorded LEVB
        np.testing.assert_allclose(list(pre_data[v].values()), pre_rec[v], rtol=1e-6)
    pre = {v: pre_rec[v] for v in job.LEVELS6}
    ours = job.levels6(pre, {v: pct[v] for v in job.LEVELS6})
    for v in job.LEVELS6:
        np.testing.assert_allclose(ours[v], post_rec[v], rtol=2e-7, err_msg=v)


def test_pre_levels_of_the_price_indices_are_one(tmp_path) -> None:
    levels = read_har(
        _old(tmp_path, "gemsim_levels6_tm10_s8-16-32_capflex/sl4levels.har")
    )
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

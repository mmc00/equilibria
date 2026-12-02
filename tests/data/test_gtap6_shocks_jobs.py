"""data/gtap6_shocks/tools: the 30 GEMSIM jobs of GTAP 6.2 (MAR-274).

``regenerate.py`` lists them, ``gtap6_job.py`` solves one. Both live outside
data/gtap7/gempack/tools so that no recorded GEMPACK result goes stale. The job
test replaces gemsim_job.run, so no GEMPACK is needed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from equilibria.sources import DATA_ROOT, GEMPACK_MODEL_DIR

TOOLS = DATA_ROOT / "gtap6_shocks" / "tools"
sys.path.insert(0, str(GEMPACK_MODEL_DIR / "tools"))
import gemsim_job  # noqa: E402  # ty: ignore[unresolved-import]


def _load(name: str):
    key = f"gtap6_shocks_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TOOLS / f"{name}.py")
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


regenerate = _load("regenerate")
job = _load("gtap6_job")

DATASETS = ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")
SHOCKS = ("numeraire", "tariff", "prod", "endow", "exptax")
CLOSURES = ("std", "unemp")


def test_30_jobs_with_their_folders_variants_and_args() -> None:
    root = Path("/d")
    js = regenerate.jobs(root=root)
    assert len(js) == 30 and len({j.folder for j in js}) == 30
    assert [(j.dataset, j.variant["experiment"]) for j in js] == [
        (ds, f"{s}_{c}") for ds in DATASETS for s in SHOCKS for c in CLOSURES
    ]
    for j in js:
        exp = j.variant["experiment"]
        data = root / "gtap6" / j.dataset
        model = root / "gtap6" / "gempack_purdue62"
        assert j.model == "gtap6" and j.name == f"gemsim_{exp}"
        assert j.folder == data / f"gemsim_{exp}" and j.data_dir == data
        assert j.needs == (data, model, root / "gtap6_shocks")
        assert j.tool == "gemsim" and j.script == "gtap6_job.py"
        assert j.args[:8] == (
            "--experiment", exp, "--model-dir", str(model), "--data-dir", str(data),
            "--cmf-dir", str(root / "gtap6_shocks" / "cmf" / j.dataset),
        )  # fmt: skip
        assert set(j.externals) == {"tablo.exe", "gemsim.exe", "sltoht.exe"}


def test_the_command_hashes_the_tab_the_dataset_and_the_tools() -> None:
    j = regenerate.jobs(root=DATA_ROOT)[0]
    cmd = regenerate.job_command(j, gp_release="11.3.004")
    assert cmd[cmd.index("--model-file") + 1] == str(
        DATA_ROOT / "gtap6" / "gempack_purdue62"
    )
    assert cmd[cmd.index("--data-dir") + 1] == str(DATA_ROOT / "gtap6" / "gtap6_3x3")
    assert cmd[cmd.index("--input") + 1] == f"tools={DATA_ROOT / 'gtap6_shocks'}"
    assert cmd[cmd.index("--tool-version") + 1] == "11.3.004"
    assert cmd[cmd.index("--variant") + 1] == 'experiment="numeraire_std"'
    assert str(TOOLS / "gtap6_job.py") in cmd


def test_dry_run_lists_the_jobs(capsys: pytest.CaptureFixture[str]) -> None:
    assert regenerate.main(["--gp-release", "11.3.004", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "30 job(s)" in out and out.count(" --variant ") == 30
    for ds in DATASETS:
        for s in SHOCKS:
            for c in CLOSURES:
                assert f"/gtap6/{ds}/gemsim_{s}_{c} " in out.replace("\\", "/")
    argv = ["--gp-release", "11.3.004", "--dry-run", "--datasets", "gtap6_3x3",
            "--only", "gemsim_tariff_unemp"]  # fmt: skip
    assert regenerate.main(argv) == 0
    assert "1 job(s)" in capsys.readouterr().out
    assert (
        regenerate.main(["--gp-release", "x", "--dry-run", "--datasets", "gtap6_5x5"])
        == 2
    )


def test_the_gempack_tools_folder_is_not_touched() -> None:
    names = {p.name for p in (GEMPACK_MODEL_DIR / "tools").glob("*.py")}
    assert not names & {"gtap6_job.py", "make_cmf.py"}


def test_the_job_runs_tablo_gemsim_sltoht_and_keeps_four_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from _fake_gempack import FakeGempack  # ty: ignore[unresolved-import]

    fake = FakeGempack()
    seen: dict[str, list[str]] = {}
    cmds: dict[str, list[str]] = {}

    def run(cmd: list[str], cwd: Path, console: Path) -> int:
        prog = Path(cmd[0]).name
        seen[prog] = sorted(p.name for p in cwd.iterdir())
        cmds[prog] = cmd
        rc = fake(cmd, cwd, console)
        if prog == "tablo.exe":  # the fake writes simple.gss
            (cwd / "gtap.gss").write_bytes(b"x")
        return rc

    monkeypatch.setattr(gemsim_job, "run", run)
    monkeypatch.setattr(gemsim_job, "RETRY_PAUSE_S", 0)
    cmf_dir = DATA_ROOT / "gtap6_shocks" / "cmf" / "gtap6_3x3"
    out = tmp_path / "out"
    out.mkdir()
    argv = ["--experiment", "tariff_unemp",
            "--model-dir", str(DATA_ROOT / "gtap6" / "gempack_purdue62"),
            "--data-dir", str(DATA_ROOT / "gtap6" / "gtap6_3x3"), "--cmf-dir", str(cmf_dir),
            "--tablo", "C:/GP/tablo.exe", "--gemsim", "C:/GP/gemsim.exe",
            "--sltoht", "C:/GP/sltoht.exe", "--release", "sltoht.exe=11.3.004",
            "--work", str(tmp_path / "work"), "--out", str(out),
            "--expect-release", "11.3.004"]  # fmt: skip
    assert job.main(argv) == 0
    assert [p for p, _ in fake.calls] == ["tablo.exe", "gemsim.exe", "sltoht.exe"]
    assert seen["tablo.exe"] == sorted(
        [
            "gtap.tab",
            "gtap.sti",
            "sets.har",
            "default.prm",
            "basedata.har",
            "tariff_unemp.cmf",
        ]
    )
    assert {p.name for p in out.iterdir()} == {
        "run.cmf", "solution.sl4", "updated.har", "sl4dump.har", "tablo.sti", "tablo_console.txt",
        "gemsim_console.txt", "sltoht_console.txt",
    }  # fmt: skip
    assert (out / "run.cmf").read_bytes() == (cmf_dir / "tariff_unemp.cmf").read_bytes()
    assert cmds["tablo.exe"][1:] == ["-sti", "gtap.sti"]
    sti = (out / "tablo.sti").read_bytes().decode("ascii")
    assert "\r\npgs ! Prepare output for GEMSIM\r\n" in sti and "wfp" not in sti
    model_sti = (DATA_ROOT / "gtap6" / "gempack_purdue62" / "gtap.sti").read_bytes()
    assert sti.count("\r\n") == model_sti.decode("ascii").count("\r\n")

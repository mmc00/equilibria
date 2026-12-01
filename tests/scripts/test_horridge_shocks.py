"""data/horridge_shocks/tools: the 24 GEMSIM jobs of Horridge's SIMPLE (MAR-274).

``regenerate.py`` lists them, ``shocks_job.py`` solves one. Both live outside
data/gtap7/gempack/tools so that no recorded GEMPACK result goes stale. The tests
replace gemsim_job.run, so no GEMPACK is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from equilibria.sources import DATA_ROOT, GEMPACK_MODEL_DIR

TOOLS = DATA_ROOT / "horridge_shocks" / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(GEMPACK_MODEL_DIR / "tools"))
import gemsim_job  # noqa: E402  # ty: ignore[unresolved-import]
import regenerate  # noqa: E402  # ty: ignore[unresolved-import]
import shocks_job  # noqa: E402  # ty: ignore[unresolved-import]

DATASETS = ("horridge_simple", "horridge_simple_d050", "horridge_simple_d100")
SHOCKS = ("prod", "pfimp", "fqexp", "ftot")
HAR = {
    "horridge_simple": "simdata.har",
    "horridge_simple_d050": "hugeD050.har",
    "horridge_simple_d100": "hugeD100.har",
}


def test_24_jobs_with_their_folders_variants_and_args() -> None:
    js = regenerate.jobs(root=Path("/d"))
    assert len(js) == 24 and len({j.folder for j in js}) == 24
    assert {(j.dataset, j.variant["experiment"]) for j in js} == {
        (ds, f"{s}_{c}") for ds in DATASETS for s in SHOCKS for c in ("fixcap", "mobcap")
    }  # fmt: skip
    for j in js:
        exp = j.variant["experiment"]
        folder = Path("/d") / j.dataset
        assert j.model == j.dataset and j.name == f"gemsim_{exp}"
        assert j.folder == folder / f"gemsim_{exp}"
        assert j.data_dir == folder and j.needs == (folder,)
        assert j.tool == "gemsim" and j.script == "shocks_job.py"
        assert j.args[:6] == (
            "--experiment",
            exp,
            "--model-dir",
            str(folder),
            "--har",
            HAR[j.dataset],
        )
        assert set(j.externals) == {"tablo.exe", "gemsim.exe", "sltoht.exe"}


def test_the_command_hashes_the_new_tools_folder_only() -> None:
    j = regenerate.jobs(root=DATA_ROOT)[0]
    cmd = regenerate.job_command(j, gp_release="11.3.004")
    assert cmd[cmd.index("--model-file") + 1] == str(DATA_ROOT / "horridge_shocks")
    assert cmd[cmd.index("--tool-version") + 1] == "11.3.004"
    assert str(TOOLS / "shocks_job.py") in cmd


def test_dry_run_lists_24_jobs(capsys: pytest.CaptureFixture[str]) -> None:
    assert regenerate.main(["--gp-release", "11.3.004", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "24 job(s)" in out and out.count(" --variant ") == 24
    assert (
        regenerate.main(
            [
                "--gp-release",
                "11.3.004",
                "--dry-run",
                "--datasets",
                "horridge_simple",
                "--only",
                "gemsim_ftot_fixcap",
            ]
        )
        == 0
    )
    assert "1 job(s)" in capsys.readouterr().out


def test_the_gempack_tools_folder_is_not_touched_by_the_group() -> None:
    names = {p.name for p in (GEMPACK_MODEL_DIR / "tools").glob("*.py")}
    assert not names & {"shocks_job.py", "make_cmf.py", "make_horridge_cmf.py"}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch):
    sys.path.insert(0, str(Path(__file__).parent))
    from _fake_gempack import FakeGempack

    f = FakeGempack()
    monkeypatch.setattr(gemsim_job, "run", f)
    monkeypatch.setattr(gemsim_job, "RETRY_PAUSE_S", 0)
    return f


def test_the_job_copies_the_dataset_it_is_given(
    tmp_path: Path, fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    for name in ("simple.tab", "hugeD050.har", "simdata.har"):
        (model / name).write_text(name)
    # as make_cmf writes it: GEMSIM names the update <cmf>.UPD (upper case; Linux tells)
    (model / "prod_fixcap.cmf").write_text("Updated File INFILE = <cmf>.UPD;\n")
    seen: list[list[str]] = []

    def spy(cmd: list[str], cwd: Path, console: Path) -> int:
        if Path(cmd[0]).name == "gemsim.exe":
            seen.append(sorted(p.name for p in cwd.iterdir()))
        return fake(cmd, cwd, console)

    monkeypatch.setattr(gemsim_job, "run", spy)
    out = tmp_path / "out"
    out.mkdir()
    argv = ["--experiment", "prod_fixcap", "--model-dir", str(model), "--har", "hugeD050.har",
            "--tablo", "C:/GP/tablo.exe", "--gemsim", "C:/GP/gemsim.exe",
            "--sltoht", "C:/GP/sltoht.exe", "--release", "sltoht.exe=11.3.004",
            "--work", str(tmp_path / "work"), "--out", str(out),
            "--expect-release", "11.3.004"]  # fmt: skip
    assert shocks_job.main(argv) == 0
    assert "hugeD050.har" in seen[0] and "simdata.har" not in seen[0]
    assert [p for p, _ in fake.calls] == ["tablo.exe", "gemsim.exe", "sltoht.exe"]
    assert {p.name for p in out.iterdir()} == {
        "run.cmf", "solution.sl4", "updated.har", "sl4dump.har", "tablo_console.txt",
        "gemsim_console.txt", "sltoht_console.txt",
    }  # fmt: skip
    assert (out / "run.cmf").read_text() == "Updated File INFILE = <cmf>.UPD;\n"

"""Re-record a gtap7 dataset's GEMPACK references with RunGTAP's programs (MAR-326).

The jobs are the GEMPACK records the dataset had at ``--from`` (a commit before
its GTAP 10A swap, read with git): each record's folder name, tool and variant are
kept, so the tests' ``reference()`` calls find the new ones, and its kind says
which vm_job.py job remakes it:

- tool gempack with shock, steps and closure capFlex/capFix: ``matrix``;
- tool gempack, variant mode altertax: ``altertax --parameters <rungtap|gams>``;
- tool gemsim, variant tab gtapv7_levels: ``matrix --levels six`` (design D5);
- tool sltoht: ``matrix --levels plain``.

Any other kind (Burfisher, dpsave swaps) is refused until vm_job.py knows it.
Each job runs under ``write_source.py`` (tool version ``rungtap-3.75``).

    uv run python data/gtap7_rungtap/tools/regenerate.py --dataset gtap7_3x3 \
        --from d2548cad --host Administrator@<vm> \
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip [--only <folder> ...] [--dry-run]

A recorded folder is skipped; a failed job leaves no folder.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
ROOT = DATA_ROOT.parent
MODEL = "gtap7/gempack_rungtap375"  # gtapv7.tab and .sti that gtapv7.exe was built from
RORDELTA = {"capFlex": "1", "capFix": "0"}


@dataclass(frozen=True)
class Job:
    folder: str  # under data/gtap7/<dataset>/
    tool: str
    variant: dict
    phases: tuple[str, ...]
    args: list[str]  # vm_job.py, before --dataset/--host/--out


def _steps(v: dict) -> str:
    return str(v["steps"]).replace("-", " ")


def job_for(folder: str, tool: str, v: dict, phases: tuple[str, ...] = ()) -> Job:
    """The vm_job.py job that remakes one record; ValueError for an unknown kind."""
    if tool == "gempack" and v.get("mode") == "altertax":
        args = ["altertax", "--parameters", str(v["parameters"])]
    elif v.get("closure") in RORDELTA and "shock" in v and "steps" in v:
        args = ["matrix", "--shock-pct", f"{v['shock']:g}", "--steps", _steps(v),
                "--rordelta", RORDELTA[v["closure"]]]  # fmt: skip
        if tool == "gemsim" and v.get("tab") == "gtapv7_levels":
            args += ["--levels", "six"]
        elif tool == "sltoht":
            args += ["--levels", "plain"]
        elif tool != "gempack" or set(v) != {"shock", "steps", "closure"}:
            raise ValueError(f"{folder}: tool {tool} variant {v} is not a known kind")
    else:
        raise ValueError(f"{folder}: tool {tool} variant {v} is not a known kind")
    return Job(folder, tool, dict(v), phases, args)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                          text=True, check=True).stdout  # fmt: skip


def jobs(dataset: str, commit: str) -> list[Job]:
    """The dataset's GEMPACK records at ``commit``, by folder name."""
    base = f"data/gtap7/{dataset}"
    out = []
    for path in sorted(_git("ls-tree", "-r", "--name-only", commit, base).split()):
        parts = path.split("/")
        if len(parts) != 5 or parts[4] != "source.yaml":
            continue
        rec = yaml.safe_load(_git("show", f"{commit}:{path}"))
        if rec.get("kind") != "result" or rec.get("tool") not in (
            "gempack",
            "gemsim",
            "sltoht",
        ):
            continue
        out.append(job_for(parts[3], rec["tool"], rec.get("variant") or {},
                           tuple(rec.get("phases") or ())))  # fmt: skip
    return out


def command(dataset: str, job: Job, args: argparse.Namespace, root: Path = DATA_ROOT) -> list[str]:  # fmt: skip
    out, data = root / "gtap7" / dataset / job.folder, root / "gtap7" / dataset
    run = [sys.executable, str(TOOLS / "vm_job.py"), *job.args[:1], "--dataset", dataset,
           *job.args[1:], "--host", args.host, "--rungtap", args.rungtap, "--out", str(out)]  # fmt: skip
    variants = [a for k, val in job.variant.items()
                for a in ("--variant", f"{k}={yaml.safe_dump(val, default_flow_style=True).strip().removesuffix('...').strip()}")]  # fmt: skip
    return [sys.executable, str(root.parent / "scripts" / "dev" / "write_source.py"),
            "--data-root", str(root), "--folder", str(out), "--kind", "result",
            "--model", "gtap7", "--dataset", dataset, "--tool", job.tool,
            "--tool-version", "rungtap-3.75", *variants,
            *(("--phases", *job.phases) if job.phases else ()),
            "--model-file", str(root / MODEL), "--data-dir", str(data),
            "--input", f"tools={root / TOOLS.parent.name}",
            "--external", f"rungtap.zip={args.rungtap_zip}@3.75-202205", "--solver", "gtapv7",
            "--notes", "Solved on a Windows VM over ssh by RunGTAP 3.75's gtapv7.exe (altparv7.exe"
            " for altertax) and sltohta.exe, no GEMPACK licence; the tool name is the one the"
            " GTAP 11 record had, so the tests find it. levels6 (tool gemsim): the six levels"
            " are pre*(1+pct/100) from gtapv7.exe's percent changes, not GEMSIM on a patched"
            " TAB (MAR-326 design D5). The machine block is the Mac that ran write_source;"
            " vm.txt names the VM and the sha256 of the programs.",
            "--", *run]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument(
        "--from", dest="commit", required=True, help="a commit before the swap"
    )
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument("--rungtap-zip", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="folder names")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.rungtap_zip = args.rungtap_zip.expanduser().resolve()
    todo = [
        j
        for j in jobs(args.dataset, args.commit)
        if not args.only or j.folder in args.only
    ]
    failed = []
    for j in todo:
        out = DATA_ROOT / "gtap7" / args.dataset / j.folder
        if (out / "source.yaml").exists():
            print(f"skip {j.folder}: recorded")
            continue
        cmd = command(args.dataset, j, args)
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        if subprocess.run(cmd).returncode:
            failed.append(j.folder)
            shutil.rmtree(out, ignore_errors=True)
    print(f"{len(todo)} job(s), failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

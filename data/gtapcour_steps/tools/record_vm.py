"""Record the five GTAPCOUR FTA jobs at Gragg 40-80-120 with RunGTAP's
gtapcour.exe on the Windows VM (MAR-274).

The jobs are this folder's cmf/ (make_cmf.py), solved by gtapcour_rungtap's
rungtap_vm_job.py and recorded by ``write_source.py`` into
``data/gtapcour/gtapcour_28x3/gempack_<experiment>_gragg40/`` with tool
``gempack`` and the variants ``experiment: <name>`` and ``steps: 40-80-120``,
next to the 20-40-60 records (``gempack_<experiment>/``). write_source runs on
the Mac; vm.txt names the VM, the program and sltohta with their sha256.

    uv run python data/gtapcour_steps/tools/record_vm.py --host Administrator@<vm> \\
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip

A recorded folder is skipped; a failed job leaves no folder.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gtapcour_steps_make_cmf",
                                              TOOLS / "make_cmf.py")  # fmt: skip
assert spec and spec.loader
make_cmf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_cmf)

VERSION, PROGRAM = "IRTSPROF", "gtapcour"
MODEL, DATASET = "gtapcour/gempack_rungtap375_irtsprof", "gtapcour/gtapcour_28x3"
DATA_FILES = ("sets.har", "default.prm", "basedata.har")
STEPS = "40-80-120"
JOB = DATA_ROOT / "gtapcour_rungtap" / "tools" / "rungtap_vm_job.py"


def folder_of(exp: str, root: Path = DATA_ROOT) -> Path:
    return root / DATASET / f"gempack_{exp}_gragg40"


def command(exp: str, args: argparse.Namespace, root: Path = DATA_ROOT) -> list[str]:
    folder = folder_of(exp, root)
    model, data = root / MODEL, root / DATASET
    job = [sys.executable, str(JOB), "--experiment", exp, "--host", args.host,
           "--rungtap", args.rungtap, "--version", VERSION, "--program", PROGRAM,
           "--model-dir", str(model), "--data-dir", str(data),
           "--cmf-dir", str(make_cmf.CMF_DIR), "--data-files", *DATA_FILES,
           "--out", str(folder)]  # fmt: skip
    return [sys.executable, str(root.parent / "scripts" / "dev" / "write_source.py"),
            "--data-root", str(root), "--folder", str(folder), "--kind", "result",
            "--model", "gtapcour", "--dataset", data.name, "--tool", "gempack",
            "--tool-version", "rungtap-3.75", "--variant", f'experiment="{exp}"',
            "--variant", f'steps="{STEPS}"', "--phases", "shock", "--model-file", str(model),
            "--data-dir", str(data), "--input", f"tools={root / TOOLS.parent.name}",
            "--input", f"job={root / 'gtapcour_rungtap'}",
            "--external", f"rungtap.zip={args.rungtap_zip}@3.75-202205", "--solver", PROGRAM,
            "--notes", f"Solved on a Windows VM over ssh by RunGTAP 3.75's {VERSION}\\{PROGRAM}.exe"
            " (no GEMPACK licence) at Gragg 40-80-120; the machine block is the Mac that"
            " ran write_source; vm.txt names the VM and the sha256 of the program and of"
            " sltohta.exe.",
            "--", *job]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument("--rungtap-zip", type=Path, required=True,
                    help="the zip RunGTAP came from")  # fmt: skip
    ap.add_argument("--only", nargs="*", help="experiment names")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.rungtap_zip = args.rungtap_zip.expanduser().resolve()
    exps = [e for e in make_cmf.EXPERIMENTS if not args.only or e in args.only]
    failed = []
    for exp in exps:
        folder = folder_of(exp)
        if (folder / "source.yaml").exists():
            print(f"skip {exp}: recorded")
            continue
        cmd = command(exp, args)
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if subprocess.run(cmd).returncode:
            failed.append(exp)
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
    print(f"{len(exps)} job(s), failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

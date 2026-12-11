"""Record the five GTAPCOUR FTA jobs at Gragg 80-160-240 and 160-320-480 with
RunGTAP's gtapcour.exe on the Windows VM (MAR-339).

The jobs are this folder's cmf/ (make_cmf.py), solved by gtapcour_rungtap's
rungtap_vm_job.py and recorded by ``write_source.py`` into
``data/gtapcour/gtapcour_28x3/gempack_<experiment>_<tag>/`` (tag gragg80 or
gragg160) with tool ``gempack`` and the variants ``experiment: <name>`` and
``steps: 80-160-240`` or ``160-320-480``, next to the 20-40-60 and 40-80-120
records. write_source runs on
the Mac; vm.txt names the VM, the program and sltohta with their sha256.

    uv run python data/gtapcour_steps_fine/tools/record_vm.py --host Administrator@<vm> \\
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
spec = importlib.util.spec_from_file_location("gtapcour_steps_fine_make_cmf",
                                              TOOLS / "make_cmf.py")  # fmt: skip
assert spec and spec.loader
make_cmf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_cmf)

VERSION, PROGRAM = "IRTSPROF", "gtapcour"
MODEL, DATASET = "gtapcour/gempack_rungtap375_irtsprof", "gtapcour/gtapcour_28x3"
DATA_FILES = ("sets.har", "default.prm", "basedata.har")
JOB = DATA_ROOT / "gtapcour_rungtap" / "tools" / "rungtap_vm_job.py"


def folder_of(exp: str, tag: str, root: Path = DATA_ROOT) -> Path:
    return root / DATASET / f"gempack_{exp}_{tag}"


def command(exp: str, tag: str, args: argparse.Namespace,
            root: Path = DATA_ROOT) -> list[str]:  # fmt: skip
    folder = folder_of(exp, tag, root)
    steps = make_cmf.STEPS[tag].replace(" ", "-")
    model, data = root / MODEL, root / DATASET
    job = [sys.executable, str(JOB), "--experiment", exp, "--host", args.host,
           "--rungtap", args.rungtap, "--version", VERSION, "--program", PROGRAM,
           "--model-dir", str(model), "--data-dir", str(data),
           "--cmf-dir", str(make_cmf.cmf_dir(tag)), "--data-files", *DATA_FILES,
           "--out", str(folder)]  # fmt: skip
    return [sys.executable, str(root.parent / "scripts" / "dev" / "write_source.py"),
            "--data-root", str(root), "--folder", str(folder), "--kind", "result",
            "--model", "gtapcour", "--dataset", data.name, "--tool", "gempack",
            "--tool-version", "rungtap-3.75", "--variant", f'experiment="{exp}"',
            "--variant", f'steps="{steps}"', "--phases", "shock", "--model-file", str(model),
            "--data-dir", str(data), "--input", f"tools={root / TOOLS.parent.name}",
            "--input", f"job={root / 'gtapcour_rungtap'}",
            "--external", f"rungtap.zip={args.rungtap_zip}@3.75-202205", "--solver", PROGRAM,
            "--notes", f"Solved on a Windows VM over ssh by RunGTAP 3.75's {VERSION}\\{PROGRAM}.exe"
            f" (no GEMPACK licence) at Gragg {steps}; the machine block is the Mac that"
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
    jobs = [(e, t) for t in make_cmf.STEPS for e in exps]
    failed = []
    for exp, tag in jobs:
        folder = folder_of(exp, tag)
        if (folder / "source.yaml").exists():
            print(f"skip {exp} {tag}: recorded")
            continue
        cmd = command(exp, tag, args)
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if subprocess.run(cmd).returncode:
            failed.append(f"{exp} {tag}")
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
    print(f"{len(jobs)} job(s), failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

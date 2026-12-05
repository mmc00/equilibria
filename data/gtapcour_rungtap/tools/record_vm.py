"""Record GTAPCOUR with RunGTAP's own gtapcour.exe on the Windows VM (MAR-274).

The 17 jobs of make_cmf.EXPERIMENTS, each solved by rungtap_vm_job.py over ssh on a
VM with RunGTAP 3.75 extracted (no GEMPACK licence needed) and recorded by
``write_source.py`` into ``data/gtapcour/gtapcour_28x3/gempack_<experiment>/`` with
tool ``gempack`` (RunGTAP's TABLO-generated program, not GEMSIM) and the variants
``experiment: <name>`` and ``steps: 20-40-60``. They sit next to the GEMSIM
references of regenerate.py (gemsim_<experiment>/), which compile the TAB kept in
this repo. The .cmf files and make_cmf.py are gtapcour_shocks's (an input of every
record); these tools sit in their own folder so that adding them did not change
gtapcour_shocks, which every GEMSIM record hashes. write_source runs on the Mac, so its machine block is the Mac's; vm.txt
in each folder names the VM, the program and sltohta with their sha256.

    uv run python data/gtapcour_rungtap/tools/record_vm.py --host Administrator@<vm> \\
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip            # all 17
    uv run python data/gtapcour_rungtap/tools/record_vm.py ... --only ftenfenr --dry-run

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
spec = importlib.util.spec_from_file_location(
    "gtapcour_shocks_make_cmf",
    TOOLS.parents[1] / "gtapcour_shocks" / "tools" / "make_cmf.py",
)
assert spec and spec.loader
make_cmf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_cmf)

VERSION, PROGRAM = "IRTSPROF", "gtapcour"  # the RunGTAP version folder and its program
DATA_FILES = ("sets.har", "default.prm", "basedata.har")  # what the .cmf names
EXTRA_FILES: tuple[str, ...] = ()  # model files a job also needs
STEPS = "20-40-60"


def command(exp: str, args: argparse.Namespace, root: Path = DATA_ROOT) -> list[str]:
    folder = root / make_cmf.DATASET / f"gempack_{exp}"
    model, data = root / make_cmf.MODEL, root / make_cmf.DATASET
    job = [sys.executable, str(TOOLS / "rungtap_vm_job.py"), "--experiment", exp,
           "--host", args.host, "--rungtap", args.rungtap, "--version", VERSION,
           "--program", PROGRAM, "--model-dir", str(model), "--data-dir", str(data),
           "--cmf-dir", str(root / make_cmf.CMF_DIR), "--data-files", *DATA_FILES,
           *(("--extra-files", *EXTRA_FILES) if EXTRA_FILES else ()), "--out", str(folder)]  # fmt: skip
    return [sys.executable, str(root.parent / "scripts" / "dev" / "write_source.py"),
            "--data-root", str(root), "--folder", str(folder), "--kind", "result",
            "--model", "gtapcour", "--dataset", data.name, "--tool", "gempack",
            "--tool-version", "rungtap-3.75", "--variant", f'experiment="{exp}"',
            "--variant", f'steps="{STEPS}"', "--phases", "shock", "--model-file", str(model),
            "--data-dir", str(data), "--input", f"tools={root / TOOLS.parent.name}",
            "--input", f"cmf={root / 'gtapcour_shocks'}",
            "--external", f"rungtap.zip={args.rungtap_zip}@3.75-202205", "--solver", PROGRAM,
            "--notes", f"Solved on a Windows VM over ssh by RunGTAP 3.75's {VERSION}\\{PROGRAM}.exe"
            " (no GEMPACK licence); the machine block is the Mac that ran write_source;"
            " vm.txt names the VM and the sha256 of the program and of sltohta.exe.",
            "--", *job]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument(
        "--rungtap-zip", type=Path, required=True, help="the zip RunGTAP came from"
    )
    ap.add_argument("--only", nargs="*", help="experiment names")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.rungtap_zip = args.rungtap_zip.expanduser().resolve()
    exps = [e for e in make_cmf.EXPERIMENTS if not args.only or e in args.only]
    failed = []
    for exp in exps:
        folder = DATA_ROOT / make_cmf.DATASET / f"gempack_{exp}"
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

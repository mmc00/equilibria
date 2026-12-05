"""One job of a RunGTAP model on the Windows VM, with RunGTAP's own program (MAR-274).

RunGTAP 3.75 ships each version's TABLO-generated program (IRTSPROF/gtapcour.exe,
TP14/GTAPTP14.exe) and sltohta.exe; they run without a GEMPACK licence, so a VM
with RunGTAP extracted (``--rungtap``, e.g. C:\\rungtap375, from
rungtap_v375_202205.zip) solves the same .cmf files as GEMSIM does on the laptop.
Over ssh (key login, PowerShell on the VM): a fresh work folder, the data files,
the .cmf and the program's .axs/.axt copied in, ``<program>.exe -cmf <exp>.cmf``,
then sltohta into sl4dump.har (RunGTAP's older sltoht asks, after the header-mapping
question, for the name of a new mapping file: headers.map; GEMPACK 11's sltoht asks
for the output format there, gemsim_job.sltoht_dump answers har). The result
folder keeps run.cmf, solution.sl4, updated.har, sl4dump.har and the two consoles;
vm.txt records the VM, the program and sltohta with their sha256.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _ssh(host: str, script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, script],
                          capture_output=True, text=True)  # fmt: skip


def _scp(src: list[str], dst: str) -> None:
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *src, dst], check=True)


def run_job(args: argparse.Namespace) -> int:
    exp, host, out = args.experiment, args.host, args.out.resolve()
    prog_dir = f"{args.rungtap}\\{args.version}"
    wd = f"{args.rungtap}\\work\\equilibria\\{args.version}\\{exp}"
    r = _ssh(host, f"Remove-Item -Recurse -Force '{wd}' -ErrorAction SilentlyContinue;"
                   f" New-Item -ItemType Directory -Force '{wd}' | Out-Null")  # fmt: skip
    if r.returncode:
        print(f"FAILED {exp}: ssh {host}: {r.stderr.strip()}", file=sys.stderr)
        return 1
    files = [str(args.data_dir / f) for f in args.data_files]
    files += [str(args.model_dir / f) for f in args.extra_files]
    files.append(str(args.cmf_dir / f"{exp}.cmf"))
    _scp(files, f"{host}:{wd.replace(chr(92), '/')}/")
    exe = f"{prog_dir}\\{args.program}.exe"
    sltoht = f"{args.rungtap}\\sltohta.exe"
    script = "; ".join([
        f"$env:PATH = '{args.rungtap};' + $env:PATH", f"cd '{wd}'",
        f"Copy-Item '{prog_dir}\\{args.program}.axs','{prog_dir}\\{args.program}.axt' .",
        f"& '{exe}' -cmf '{exp}.cmf' *> gemsim_console.txt",
        "if (Select-String -Path gemsim_console.txt -Pattern 'completed without error' -Quiet) {"
        f" \"`n{exp}`nc`nn`nheaders.map`nsl4dump.har`ne`n\" | Out-File -Encoding ascii dump.sti;"
        f" & '{sltoht}' -sti dump.sti *> sltoht_console.txt }}",
        "\"host: $env:COMPUTERNAME\"; \"os: $((Get-CimInstance Win32_OperatingSystem).Caption)\"",
        f"\"program: {exe} sha256 $((Get-FileHash '{exe}').Hash.ToLower())\"",
        f"\"sltohta: {sltoht} sha256 $((Get-FileHash '{sltoht}').Hash.ToLower())\"",
    ])  # fmt: skip
    r = _ssh(host, script)
    (out / "vm.txt").write_text(r.stdout, encoding="utf-8")
    names = {"gemsim_console.txt": "gemsim_console.txt", f"{exp}.cmf": "run.cmf",
             f"{exp}.sl4": "solution.sl4", f"{exp}_data.har": "updated.har",
             "sl4dump.har": "sl4dump.har", "sltoht_console.txt": "sltoht_console.txt"}  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        for src, dst in names.items():
            try:
                _scp([f"{host}:{wd.replace(chr(92), '/')}/{src}"], f"{tmp}/{dst}")
            except subprocess.CalledProcessError:
                print(f"FAILED {exp}: no {src} on the VM", file=sys.stderr)
                return 1
        raw = Path(tmp, "gemsim_console.txt").read_bytes()
        # PowerShell's *> writes UTF-16 with a BOM
        console = raw.decode(
            "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8",
            errors="replace",
        )
        if "completed without error" not in console:
            print(f"FAILED {exp}: the program did not complete", file=sys.stderr)
            return 1
        for f in Path(tmp).iterdir():
            shutil.copy2(f, out / f.name)
    print(f"OK rungtap-vm {args.version} {exp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument(
        "--version", required=True, help="RunGTAP version folder, e.g. IRTSPROF"
    )
    ap.add_argument("--program", required=True, help="its program, e.g. gtapcour")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cmf-dir", type=Path, required=True)
    ap.add_argument("--data-files", nargs="+", required=True)
    ap.add_argument(
        "--extra-files", nargs="*", default=[], help="from the model folder"
    )
    ap.add_argument("--out", type=Path, required=True)
    return run_job(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

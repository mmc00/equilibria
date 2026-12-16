"""One GTAP 6.2 run on the Windows VM with RunGTAP's CORRSENS program (MAR-326).

RunGTAP 3.75 has no plain GTAP 6.2 program; ``CORRSENS\\gtap.exe`` is GTAP 6.2
plus a sensitivity add-on and runs without a GEMPACK licence. With the add-on
switched off it is GTAP 6.2 on a base where ``ESBM = 2 * ESBD`` (it computes
ESUBM as twice ESUBD; data/gtap10/tools/build_bases.py writes such bases):

- the .cmf (data/gtap6_rungtap/cmf) has ``CORRSENS_LINES`` before the shock;
- the VM gets a copy of ``default.prm`` with the add-on's headers neutral
  (``vm_prm``: no noise, variance share 1/6), never committed.

Over ssh, as data/gtapcour_rungtap/tools/rungtap_vm_job.py: a fresh work folder,
the data and the .cmf copied in, ``gtap.exe -cmf <exp>.cmf``, then ``sltohta``
into ``sl4dump.har``. The result folder gets run.cmf, solution.sl4, updated.har,
sl4dump.har, the two consoles and vm.txt (the VM, the program and sltohta with
their sha256). It fails, and writes nothing to ``--out``, when the console does
not say the program completed or any file, ``sl4dump.har`` included, is missing.

    uv run python data/gtap6_rungtap/tools/corrsens_job.py --dataset gtap6_3x3 \
        --experiment endow_std --host Administrator@192.168.88.59 --out <folder>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har
from equilibria.sources import DATA_ROOT

CMF_DIR = DATA_ROOT / "gtap6_rungtap" / "cmf"
VERSION = "CORRSENS"
PROGRAM = "gtap"
DONE = "completed without error"


def vm_prm(prm: dict[str, HeaderArray], sets: dict[str, HeaderArray]) -> dict[str, HeaderArray]:  # fmt: skip
    """``default.prm`` plus the add-on's headers, neutral: no noise (EDUM, ASHK,
    ADUM, COVE, CHLE, COVA, CHLA zero) and the variance shares VEDM and VADM 1/6.
    COVA and CHLA run over (TRAD_COMM x REG) twice and are written with no set
    information, as the program reads them. No XX* header (the program stops on them)."""
    trad = [str(e).strip() for e in prm["ESBD"].set_elements[0]]
    reg = [str(e).strip() for e in sets["H1"].array]
    n, nr = len(trad), len(reg)

    def arr(name: str, shape: tuple[int, ...], sets_: list[str], els: list[list[str]]) -> HeaderArray:  # fmt: skip
        return HeaderArray(name=name, coeff_name=name, long_name=f"CORRSENS {name} (add-on off)",
                           array=np.zeros(shape, dtype=np.float32), set_names=sets_,
                           set_elements=els)  # fmt: skip

    def share(name: str) -> HeaderArray:
        return HeaderArray(name=name, coeff_name=name, long_name=f"CORRSENS {name} (add-on off)",
                           array=np.array([1 / 6], dtype=np.float32), set_names=[],
                           set_elements=[])  # fmt: skip

    out = {k: v for k, v in prm.items() if not k.startswith("XX")}
    out["EDUM"] = arr("EDUM", (n,), ["TRAD_COMM"], [trad])
    out["VEDM"] = share("VEDM")
    out["COVE"] = arr("COVE", (n, n), ["TRAD_COMM", "TRAD_COMM"], [trad, trad])
    out["CHLE"] = arr("CHLE", (n, n), ["TRAD_COMM", "TRAD_COMM"], [trad, trad])
    out["ASHK"] = arr("ASHK", (n, nr), ["TRAD_COMM", "REG"], [trad, reg])
    out["ADUM"] = arr("ADUM", (n, nr), ["TRAD_COMM", "REG"], [trad, reg])
    out["VADM"] = share("VADM")
    out["COVA"] = arr("COVA", (n * nr, n * nr), [], [])
    out["CHLA"] = arr("CHLA", (n * nr, n * nr), [], [])
    return out


def _ssh(host: str, script: str) -> tuple[int, str]:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, script],
                       capture_output=True, text=True)  # fmt: skip
    return r.returncode, r.stdout


def _put(files: list[Path], host: str, dest: str) -> None:
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *map(str, files), f"{host}:{dest}"],
                   check=True)  # fmt: skip


def _get(host: str, src: str, dst: Path) -> bool:
    r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{host}:{src}", str(dst)])
    return r.returncode == 0


def _text(raw: bytes) -> str:
    """A console: PowerShell's ``*>`` writes UTF-16 with a BOM."""
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return raw.decode(enc, errors="replace")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--experiment", required=True, help="<shock>_<closure>")
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    exp, data = a.experiment, DATA_ROOT / "gtap6" / a.dataset
    prog = f"{a.rungtap}\\{VERSION}"
    wd = f"{a.rungtap}\\work\\equilibria\\{VERSION}\\{exp}"
    wd_scp = wd.replace("\\", "/")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "in").mkdir()
        for f in ("sets.har", "basedata.har"):
            shutil.copy2(data / f, t / "in" / f)
        write_har(t / "in" / "default.prm",
                  vm_prm(read_har(data / "default.prm"), read_har(data / "sets.har")))  # fmt: skip
        shutil.copy2(CMF_DIR / a.dataset / f"{exp}.cmf", t / "in" / f"{exp}.cmf")
        _ssh(a.host, f"Remove-Item -Recurse -Force '{wd}' -ErrorAction SilentlyContinue;"
                     f" New-Item -ItemType Directory -Force '{wd}' | Out-Null")  # fmt: skip
        _put(sorted((t / "in").iterdir()), a.host, wd_scp + "/")
        exe, sltoht = f"{prog}\\{PROGRAM}.exe", f"{a.rungtap}\\sltohta.exe"
        _, info = _ssh(a.host, "; ".join([
            f"$env:PATH = '{a.rungtap};' + $env:PATH", f"cd '{wd}'",
            f"Copy-Item '{prog}\\{PROGRAM}.axs','{prog}\\{PROGRAM}.axt' .",
            f"& '{exe}' -cmf '{exp}.cmf' *> gemsim_console.txt",
            f"if (Select-String -Path gemsim_console.txt -Pattern '{DONE}' -Quiet) {{"
            f" \"`n{exp}`nc`nn`nheaders.map`nsl4dump.har`ne`n\" | Out-File -Encoding ascii dump.sti;"
            f" & '{sltoht}' -sti dump.sti *> sltoht_console.txt }}",
            "\"host: $env:COMPUTERNAME\"; \"os: $((Get-CimInstance Win32_OperatingSystem).Caption)\"",
            f"\"program: {exe} sha256 $((Get-FileHash '{exe}').Hash.ToLower())\"",
            f"\"sltohta: {sltoht} sha256 $((Get-FileHash '{sltoht}').Hash.ToLower())\"",
        ]))  # fmt: skip
        names = {"gemsim_console.txt": "gemsim_console.txt", f"{exp}.cmf": "run.cmf",
                 f"{exp}.sl4": "solution.sl4", f"{exp}_data.har": "updated.har",
                 "sl4dump.har": "sl4dump.har", "sltoht_console.txt": "sltoht_console.txt"}  # fmt: skip
        (t / "out").mkdir()
        got = {
            dst
            for src, dst in names.items()
            if _get(a.host, f"{wd_scp}/{src}", t / "out" / dst)
        }
        console = (
            _text((t / "out" / "gemsim_console.txt").read_bytes())
            if "gemsim_console.txt" in got
            else ""
        )
        if DONE not in console:
            print(f"FAILED {exp}: the program did not complete", file=sys.stderr)
            return 1
        missing = sorted(set(names.values()) - got)
        if missing:
            print(f"FAILED {exp}: no {', '.join(missing)} from the VM", file=sys.stderr)
            return 1
        (t / "out" / "vm.txt").write_text(info, encoding="utf-8")
        a.out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(t / "out", a.out, dirs_exist_ok=True)
    print(f"OK corrsens {a.dataset} {exp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

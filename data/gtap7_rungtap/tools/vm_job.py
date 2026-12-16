"""One GTAP 7 reference on the Windows VM with RunGTAP's own programs (MAR-326).

RunGTAP 3.75's gtapv7.exe is compiled from the gtapv7.tab this repository keeps
in data/gtap7/gempack_rungtap375 (same sha256) and runs without a GEMPACK
licence; its sltohta.exe dumps the solution as GEMPACK's sltoht does (checked on
gtap7_3x3 tm10 capflex, 2026-12-14: sl4dump.har and updated.har bit for bit).

``matrix``: the job of data/gtap7/gempack/tools/run_gempack_matrix.py --out (its
``prepare`` writes the run folder and the .cmf, imported, not edited: every
GEMPACK record hashes that folder), solved on the VM over ssh. The result folder
gets the files ``collect_job`` names (updated.har, decomp.har, sl4dump.har,
run.cmf, solve_console.txt, sltoht_console.txt) and vm.txt (the VM, the program
and sltohta with their sha256). It fails, and writes nothing to ``--out``, when
the console does not say the program completed or any of them is missing.

``levels6`` (design D5): the six levels GEMSIM reported from a patched TAB
(y, qinv, rore, pinv, pva, pe) follow from gtapv7.exe's percent changes,
``post = pre * (1 + pct / 100)`` (``levels6``), checked on the recorded GTAP 11
run in tests/data/test_gtap7_rungtap.py.

    uv run python data/gtap7_rungtap/tools/vm_job.py matrix --dataset gtap7_3x3 \
        --host Administrator@192.168.88.59 --shock-pct 10 --steps "8 16 32" \
        --rordelta 1 --out <folder>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from equilibria.sources import DATA_ROOT

sys.path.insert(0, str(DATA_ROOT / "gtap7" / "gempack" / "tools"))
import run_gempack_matrix as matrix  # noqa: E402  # ty: ignore[import-not-found]

DONE = "completed without error"
PROGRAM = "gtapv7"
LEVELS6 = ("y", "qinv", "rore", "pinv", "pva", "pe")


def levels6(pre: dict[str, np.ndarray], pct: dict[str, np.ndarray]) -> dict[str, np.ndarray]:  # fmt: skip
    """Post-simulation levels of percent-change variables: ``pre * (1 + pct/100)``."""
    return {
        v: np.asarray(pre[v], float) * (1.0 + np.asarray(pct[v], float) / 100.0)
        for v in pre
    }


def _ssh(host: str, script: str) -> tuple[int, str]:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, script],
                       capture_output=True, text=True)  # fmt: skip
    return r.returncode, r.stdout


def _put(files: list[Path], host: str, dest: str) -> None:
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *map(str, files), f"{host}:{dest}"],
                   check=True)  # fmt: skip


def _get(host: str, src: str, dst: Path) -> bool:
    return subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{host}:{src}", str(dst)]).returncode == 0  # fmt: skip


def _prepare(a: argparse.Namespace, run_root: Path) -> tuple[Path, str]:
    """run_gempack_matrix's run folder; the .cmf names the auxiliary files
    ``gtapv7``, copied next to it on the VM."""
    return matrix.prepare(a.dataset, a.shock_pct, a.steps, rordelta=a.rordelta,
                          run_root=run_root, aux=PROGRAM)  # fmt: skip


def _text(raw: bytes) -> str:
    """A console: PowerShell's ``*>`` writes UTF-16 with a BOM."""
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return raw.decode(enc, errors="replace")


def run_matrix(a: argparse.Namespace) -> int:
    wd = f"{a.rungtap}\\work\\equilibria\\gtap7\\{a.dataset}"
    wd_scp = wd.replace("\\", "/")
    with tempfile.TemporaryDirectory() as tmp:
        run_dir, tag = _prepare(a, Path(tmp) / "run")
        _ssh(a.host, f"Remove-Item -Recurse -Force '{wd}' -ErrorAction SilentlyContinue;"
                     f" New-Item -ItemType Directory -Force '{wd}' | Out-Null")  # fmt: skip
        _put(sorted(p for p in run_dir.iterdir() if p.is_file()), a.host, wd_scp + "/")
        exe, sltoht = f"{a.rungtap}\\{PROGRAM}.exe", f"{a.rungtap}\\sltohta.exe"
        _, info = _ssh(a.host, "; ".join([
            f"$env:PATH = '{a.rungtap};' + $env:PATH", f"cd '{wd}'",
            f"Copy-Item '{a.rungtap}\\{PROGRAM}.axs','{a.rungtap}\\{PROGRAM}.axt' .",
            f"& '{exe}' -cmf '{tag}.cmf' *> solve_console.txt",
            f"if (Select-String -Path solve_console.txt -Pattern '{DONE}' -Quiet) {{"
            f" \"`n{tag}`nc`nn`nheaders.map`nsl4dump.har`ne`n\" | Out-File -Encoding ascii dump.sti;"
            f" & '{sltoht}' -sti dump.sti *> sltoht_console.txt }}",
            "\"host: $env:COMPUTERNAME\"; \"os: $((Get-CimInstance Win32_OperatingSystem).Caption)\"",
            f"\"program: {exe} sha256 $((Get-FileHash '{exe}').Hash.ToLower())\"",
            f"\"sltohta: {sltoht} sha256 $((Get-FileHash '{sltoht}').Hash.ToLower())\"",
        ]))  # fmt: skip
        names = {f"updated_{tag}.har": "updated.har", "decomp.har": "decomp.har",
                 "sl4dump.har": "sl4dump.har", f"{tag}.cmf": "run.cmf",
                 "solve_console.txt": "solve_console.txt",
                 "sltoht_console.txt": "sltoht_console.txt"}  # fmt: skip
        got_dir = Path(tmp) / "out"
        got_dir.mkdir()
        got = {
            dst
            for src, dst in names.items()
            if _get(a.host, f"{wd_scp}/{src}", got_dir / dst)
        }
        console = (
            _text((got_dir / "solve_console.txt").read_bytes())
            if "solve_console.txt" in got
            else ""
        )
        if DONE not in console:
            print(
                f"FAILED {a.dataset} {tag}: the program did not complete",
                file=sys.stderr,
            )
            return 1
        missing = sorted(set(names.values()) - got)
        if missing:
            print(
                f"FAILED {a.dataset} {tag}: no {', '.join(missing)} from the VM",
                file=sys.stderr,
            )
            return 1
        for c in ("solve_console.txt", "sltoht_console.txt"):
            text = _text((got_dir / c).read_bytes())
            (got_dir / c).write_text(
                text.replace(wd, "<work>").replace(wd_scp, "<work>"), encoding="utf-8"
            )
        (got_dir / "vm.txt").write_text(info, encoding="utf-8")
        a.out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(got_dir, a.out, dirs_exist_ok=True)
    print(f"OK {PROGRAM} {a.dataset} {tag}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("matrix", help="one run_gempack_matrix job")
    m.add_argument("--dataset", required=True)
    m.add_argument("--shock-pct", type=float, default=10.0)
    m.add_argument("--steps", default="8 16 32")
    m.add_argument("--rordelta", type=int, choices=(0, 1), required=True)
    for p in (m,):
        p.add_argument("--host", required=True, help="user@vm, ssh with a key")
        p.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return run_matrix(a)


if __name__ == "__main__":
    raise SystemExit(main())

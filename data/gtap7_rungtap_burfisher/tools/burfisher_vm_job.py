"""One nus333 or 9x10 GEMPACK reference on the Windows VM, without a licence (MAR-326).

The jobs of data/gtap7/gempack/tools (burfisher_job, gemsim_job gragg, swap_job,
levels_job), solved by RunGTAP 3.75's own programs over ssh. The command files come
from those modules' functions, imported, not edited (every GEMPACK record hashes
that folder), and the ssh side from data/gtap7_rungtap/tools/vm_job.py, likewise.

``burfisher``  one of the book's experiments, ``--method book`` as the .exp has it or
               ``--method gragg`` with Johansen 1-step rewritten to Gragg 2-4-6. The
               uncondensed model is gtapuv7.exe; gtapv7.exp runs gtapv7.exe.
``dump``       sltohta on a recorded solution.sl4: sl4dump.har and, with ``--levels``,
               sl4levels.har. ``six`` adds the levels GEMSIM reported from a TAB with
               ``orig_level`` on six variables: ``pre * (1 + pct / 100)`` (vm_job.with_six).
``swap``       a uniform tm shock with the closure dpsave = del_tbalry on one region;
               with ``--sl4dump`` it keeps the solution and its levels instead, and
               refuses a solution whose percent changes are not that dump's.

A job writes nothing to ``--out`` unless the program completed and every file came back.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT, dataset_dir, own_files

sys.path[:0] = [str(DATA_ROOT / "gtap7" / "gempack" / "tools"),
                str(DATA_ROOT / "gtap7_rungtap" / "tools")]  # fmt: skip
import export_sl4_levels as export  # noqa: E402  # ty: ignore[import-not-found]
import gemsim_job  # noqa: E402  # ty: ignore[import-not-found]
import swap_job  # noqa: E402  # ty: ignore[import-not-found]
import target_shocks  # noqa: E402  # ty: ignore[import-not-found]
import vm_job  # noqa: E402  # ty: ignore[import-not-found]

PACKAGE = "nus333"
SOLVED = ("summary.har", "decomp.har", "volume.har", "updated.har")


def _program_lines(exe: str) -> list[str]:
    return [f"\"program: {exe} sha256 $((Get-FileHash '{exe}').Hash.ToLower())\""]


def solve_script(rungtap: str, wd: str, program: str, stem: str, *, dump: bool) -> str:
    """``<program>.exe -cmf <stem>.cmf`` and, with ``dump``, sltohta on its solution."""
    exe = f"{rungtap}\\{program}.exe"
    lines = [f"$env:PATH = '{rungtap};' + $env:PATH", f"cd '{wd}'",
             f"Copy-Item '{rungtap}\\{program}.axs','{rungtap}\\{program}.axt' .",
             f"& '{exe}' -cmf '{stem}.cmf' *> solve_console.txt"]  # fmt: skip
    if dump:
        lines.append(f"if (Select-String -Path solve_console.txt -Pattern '{vm_job.DONE}' -Quiet)"
                     f" {{ {_dump(rungtap, stem, levels=True)} }}")  # fmt: skip
    return "; ".join([*lines, *_host_lines(), *_program_lines(exe),
                      *(_program_lines(f"{rungtap}\\sltohta.exe") if dump else ())])  # fmt: skip


def dump_script(rungtap: str, wd: str, stem: str, *, levels: bool) -> str:
    return "; ".join([f"cd '{wd}'", _dump(rungtap, stem, levels=levels), *_host_lines(),
                      *_program_lines(f"{rungtap}\\sltohta.exe")])  # fmt: skip


def _host_lines() -> list[str]:
    # the registry: Win32_OperatingSystem needs an administrator over ssh
    return ["\"host: $env:COMPUTERNAME\"",
            "\"os: $((Get-ItemProperty 'HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion').ProductName)\""]  # fmt: skip


def _dump(rungtap: str, stem: str, *, levels: bool) -> str:
    """sltohta's percent changes and, with ``levels``, its -SHL -SIC levels text."""
    sltoht = f"{rungtap}\\sltohta.exe"
    out = (f"\"`n{stem}`nc`nn`nheaders.map`nsl4dump.har`ne`n\" | Out-File -Encoding ascii dump.sti;"
           f" & '{sltoht}' -sti dump.sti *> sltoht_console.txt")  # fmt: skip
    if levels:
        out += (f"; [IO.File]::WriteAllText(\"$PWD\\lev.sti\", \"SHL`r`nSIC`r`n`r`n{stem}`r`nc`r`n{stem}_levels.txt`r`ne`r`n\");"
                f" & '{sltoht}' -sti lev.sti *> levels_console.txt")  # fmt: skip
    return out


def burfisher_cmf(
    experiment: str, method: str, package: Path
) -> tuple[bytes, str, list]:
    """The command file of one experiment, its program and its ``target%`` cells."""
    program = "gtapv7" if experiment == "gtapv7" else "gtapuv7"
    exp = (
        gemsim_job.exp_file(package, experiment)
        .read_bytes()
        .decode(target_shocks.ENCODING)
    )
    targets: list = []
    if method == "gragg":
        exp, _ = gemsim_job.gragg_method(exp.replace("\r\n", "\n"))
        exp, targets = target_shocks.translate(exp, package)
        exp = swap_job.crlf(exp)
    # every file of the job sits in its work folder: names without a path
    text = gemsim_job.cmf_text(PurePosixPath(program), PurePosixPath(), exp)
    return text.encode(target_shocks.ENCODING), program, targets


def write_levels(got: Path, stem: str, *, six: bool) -> None:
    """``sl4levels.har`` from sltohta's levels text; every variable must agree with
    the percent changes of ``sl4dump.har``."""
    dump = read_har(got / "sl4dump.har")
    levels = export.parse_levels(got / f"{stem}_levels.txt")
    if six:
        levels = vm_job.with_six(levels, vm_job.levb6(dataset_dir(PACKAGE), dump), dump)
    if not export.build_levels_har(levels, got / "sl4dump.har", got / "sl4levels.har"):
        raise RuntimeError("no levels written")


def same_changes(a: Path, b: Path) -> list[str]:
    """The variables whose percent changes differ between two sl4dump.har."""
    # XXCD, XXTD...: when and by whom the file was written
    x, y = (
        {k: h for k, h in read_har(f).items() if not k.startswith("XX")} for f in (a, b)
    )
    if x.keys() != y.keys():
        return sorted(x.keys() ^ y.keys())
    return [
        k
        for k in x
        if not np.array_equal(np.asarray(x[k].array), np.asarray(y[k].array))
    ]


def _workdir(a: argparse.Namespace, name: str) -> str:
    return f"{a.rungtap}\\work\\equilibria\\burfisher\\{name}"


def _send(a: argparse.Namespace, wd: str, files: list[Path]) -> None:
    vm_job._fresh(a, wd)
    vm_job._put(files, a.host, wd.replace("\\", "/") + "/")


def run_burfisher(a: argparse.Namespace) -> int:
    package = dataset_dir(PACKAGE)
    cmf, program, targets = burfisher_cmf(a.experiment, a.method, package)
    wd = _workdir(a, f"{a.method}_{a.experiment}")
    what = f"{program} {a.experiment} {a.method}"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "run.cmf").write_bytes(cmf)
        inputs = [f for f in own_files(package) if f.suffix in (".har", ".prm", ".shk")]
        _send(a, wd, [*inputs, Path(tmp) / "run.cmf"])
        _, info = vm_job._ssh(
            a.host, solve_script(a.rungtap, wd, program, "run", dump=False)
        )
        console = "solve_console.txt" if a.method == "book" else "gemsim_console.txt"
        rename = {f: f for f in (*SOLVED, "solution.sl4", "run.cmf")}
        rename["solve_console.txt"] = console
        got = Path(tmp) / "got"
        have = vm_job._fetch(a, wd, list(rename), got)
        if targets and "updated.har" in have:
            bad = target_shocks.check(got / "updated.har", targets)
            if bad:
                print(f"FAILED {what}: target% not reached: {bad}", file=sys.stderr)
                return 1
        return vm_job._finish(a, wd, got, have, rename, info, what)


def run_dump(a: argparse.Namespace) -> int:
    solution = a.solution / "solution.sl4"
    what = f"sltohta {a.solution.parent.name}/{a.solution.name} levels={a.levels}"
    wd = _workdir(a, f"dump_{a.solution.parent.name}_{a.solution.name}")
    levels = a.levels != "none"
    with tempfile.TemporaryDirectory() as tmp:
        _send(a, wd, [solution])
        _, info = vm_job._ssh(
            a.host, dump_script(a.rungtap, wd, "solution", levels=levels)
        )
        got = Path(tmp) / "got"
        names = ["sl4dump.har", "sltoht_console.txt"]
        extra = ["solution_levels.txt", "levels_console.txt"] if levels else []
        missing = sorted({*names, *extra} - vm_job._fetch(a, wd, names + extra, got))
        if missing:
            print(
                f"FAILED {what}: no {', '.join(missing)} from the VM", file=sys.stderr
            )
            return 1
        if levels:
            write_levels(got, "solution", six=a.levels == "six")
            names += ["sl4levels.har", "levels_console.txt"]
        _keep(a.out, got, names, wd, info)
    print(f"OK {what}")
    return 0


def _keep(out: Path, got: Path, names: list[str], wd: str, info: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n.endswith("_console.txt"):
            text = vm_job._text((got / n).read_bytes())
            for path in (wd, wd.replace("\\", "/")):
                text = text.replace(path, "<work>")
            (out / n).write_text(text, encoding="utf-8")
        else:
            shutil.copy2(got / n, out / n)
    (out / "vm.txt").write_text(info, encoding="utf-8")


def run_swap(a: argparse.Namespace) -> int:
    what = f"gtapv7 {a.dataset} tm{a.shock:g} dpsaveSwap"
    template = (
        DATA_ROOT / "gtap7/gempack/tools/cmf" / f"{a.dataset}_tm10_dpsaveswap.cmf"
    )
    text = swap_job.from_template(template.read_bytes().decode(target_shocks.ENCODING),
                                  shock=a.shock, aux=Path("gtapv7"))  # fmt: skip
    resolve = a.sl4dump is not None
    wd = _workdir(a, f"{'levels' if resolve else 'swap'}_{a.dataset}_tm{a.shock:g}")
    with tempfile.TemporaryDirectory() as tmp:
        cmf = Path(tmp) / "run.cmf"
        cmf.write_bytes(swap_job.crlf(text).encode(target_shocks.ENCODING))
        _send(a, wd, [*(dataset_dir(a.dataset) / f for f in swap_job.INPUT_FILES), cmf])
        _, info = vm_job._ssh(
            a.host, solve_script(a.rungtap, wd, "gtapv7", "run", dump=True)
        )
        got = Path(tmp) / "got"
        if not resolve:
            rename = {f: f for f in ("updated.har", "decomp.har", "sl4dump.har", "run.cmf",
                                     "solve_console.txt", "sltoht_console.txt")}  # fmt: skip
            have = vm_job._fetch(a, wd, list(rename), got)
            return vm_job._finish(a, wd, got, have, rename, info, what)
        rename = {"run.sl4": "solution.sl4", "sl4levels.har": "sl4levels.har"}
        rename |= {f: f for f in ("run.cmf", "solve_console.txt", "levels_console.txt")}
        have = vm_job._fetch(a, wd, [*(set(rename) - {"sl4levels.har"}), "sl4dump.har",
                                     "run_levels.txt"], got)  # fmt: skip
        if {"sl4dump.har", "run_levels.txt"} <= have:
            differ = same_changes(got / "sl4dump.har", a.sl4dump)
            if differ:
                print(
                    f"FAILED {what}: not the recorded solution: {differ}",
                    file=sys.stderr,
                )
                return 1
            write_levels(got, "run", six=False)
            have.add("sl4levels.har")
        return vm_job._finish(a, wd, got, have, rename, info, f"{what} levels")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("burfisher")
    b.add_argument("--experiment", required=True)
    b.add_argument("--method", required=True, choices=("book", "gragg"))
    d = sub.add_parser("dump")
    d.add_argument(
        "--solution", type=Path, required=True, help="a recorded result folder"
    )
    d.add_argument("--levels", choices=("none", "plain", "six"), default="none")
    s = sub.add_parser("swap")
    s.add_argument("--dataset", required=True)
    s.add_argument("--shock", type=float, required=True)
    s.add_argument(
        "--sl4dump", type=Path, help="keep the levels, checked against this dump"
    )
    for p in (b, d, s):
        p.add_argument("--host", required=True, help="user@vm, ssh with a key")
        p.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"burfisher": run_burfisher, "dump": run_dump, "swap": run_swap}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())

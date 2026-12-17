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

from equilibria.babel.har.reader import read_har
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


def levb6(ds_dir: Path, sl4dump: dict) -> dict[str, np.ndarray]:
    """Pre-simulation levels of the six from the data, shaped as their sl4dump
    headers: y = INCOME, qinv = REGINV, rore = RORC*(KB/KE)^RORFLEX (as the
    patched TAB's orig_level and tests/compare/oracles/levb_six_vars.py), and
    the price indices pinv, pva, pe at 1."""
    b = read_har(ds_dir / "basedata.har")
    s = read_har(ds_dir / "sets.har")
    p = read_har(ds_dir / "default.prm")

    def arr(h: dict, k: str) -> np.ndarray:
        return np.asarray(h[k].array, dtype=np.float64)

    endw = [str(x).strip().lower() for x in np.ravel(s["ENDW"].array)]
    income = (arr(b, "VDPP") + arr(b, "VMPP")).sum(axis=0) + (arr(b, "VDGP") + arr(b, "VMGP")).sum(axis=0) + arr(b, "SAVE")  # fmt: skip
    reginv = (arr(b, "VDIP") + arr(b, "VMIP")).sum(axis=0)
    vkb, vdep = arr(b, "VKB"), arr(b, "VDEP")
    grosscap = arr(b, "EVOS")[endw.index("capital")].sum(axis=0)
    rorc = (grosscap - vdep) / vkb
    rore = rorc * (vkb / (vkb - vdep + reginv)) ** arr(p, "RFLX")
    shape = {name: np.asarray(h.array).shape for h in sl4dump.values()
             if (name := str(h.long_name).split(" ", 1)[0]) in LEVELS6}  # fmt: skip
    out = {"y": income, "qinv": reginv, "rore": rore}
    out |= {v: np.ones(shape[v]) for v in ("pinv", "pva", "pe")}
    return out


def with_six(levels: dict, pre: dict[str, np.ndarray], sl4dump: dict) -> dict:
    """``levels`` (export_sl4_levels.parse_levels: name -> (pct, pre, post, change),
    FORTRAN order) with the six from gtapv7.exe's percent changes and ``pre``."""
    pct = {name: np.asarray(h.array, dtype=np.float64) for h in sl4dump.values()
           if (name := str(h.long_name).split(" ", 1)[0]) in LEVELS6}  # fmt: skip
    post = levels6(pre, pct)
    out = dict(levels)
    for v in LEVELS6:
        x, b, a = (
            np.ravel(np.asarray(z, dtype=np.float64), order="F")
            for z in (pct[v], pre[v], post[v])
        )
        out[v] = (x, b, a, a - b)
    return out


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


def _fresh(a: argparse.Namespace, wd: str) -> None:
    _ssh(a.host, f"Remove-Item -Recurse -Force '{wd}' -ErrorAction SilentlyContinue;"
                 f" New-Item -ItemType Directory -Force '{wd}' | Out-Null")  # fmt: skip


def _solve_script(a: argparse.Namespace, wd: str, tag: str, levels: bool) -> str:
    """gtapv7.exe on ``<tag>.cmf``; when it completed, sltohta's dump (and, with
    ``levels``, its -SHL -SIC levels text); then what vm.txt records."""
    exe, sltoht = f"{a.rungtap}\\{PROGRAM}.exe", f"{a.rungtap}\\sltohta.exe"
    lev = (f" [IO.File]::WriteAllText(\"$PWD\\lev.sti\", \"SHL`r`nSIC`r`n`r`n{tag}`r`nc`r`n{tag}_levels.txt`r`ne`r`n\");"
           f" & '{sltoht}' -sti lev.sti *> levels_console.txt;") if levels else ""  # fmt: skip
    return "; ".join([
        f"$env:PATH = '{a.rungtap};' + $env:PATH", f"cd '{wd}'",
        f"Copy-Item '{a.rungtap}\\{PROGRAM}.axs','{a.rungtap}\\{PROGRAM}.axt' .",
        f"& '{exe}' -cmf '{tag}.cmf' *> solve_console.txt",
        f"if (Select-String -Path solve_console.txt -Pattern '{DONE}' -Quiet) {{"
        f" \"`n{tag}`nc`nn`nheaders.map`nsl4dump.har`ne`n\" | Out-File -Encoding ascii dump.sti;"
        f" & '{sltoht}' -sti dump.sti *> sltoht_console.txt;{lev} }}",
        "\"host: $env:COMPUTERNAME\"; \"os: $((Get-CimInstance Win32_OperatingSystem).Caption)\"",
        f"\"program: {exe} sha256 $((Get-FileHash '{exe}').Hash.ToLower())\"",
        f"\"sltohta: {sltoht} sha256 $((Get-FileHash '{sltoht}').Hash.ToLower())\"",
    ])  # fmt: skip


def _fetch(a: argparse.Namespace, wd: str, names: list[str], dest: Path) -> set[str]:
    dest.mkdir(parents=True, exist_ok=True)
    wd_scp = wd.replace("\\", "/")
    return {n for n in names if _get(a.host, f"{wd_scp}/{n}", dest / n)}


def _levels_har(a: argparse.Namespace, got: Path, six: bool) -> None:
    """``sl4levels.har`` from sltohta's levels text against the run's sl4dump
    (export_sl4_levels.build_levels_har), the six added when ``six`` (D5)."""
    import export_sl4_levels as export  # ty: ignore[import-not-found]

    levels = export.parse_levels(next(got.glob("*_levels.txt")))
    if six:
        dump = read_har(got / "sl4dump.har")
        from equilibria.sources import dataset_dir

        levels = with_six(levels, levb6(dataset_dir(a.dataset), dump), dump)
    if not export.build_levels_har(levels, got / "sl4dump.har", got / "sl4levels.har"):
        raise RuntimeError("no levels written")


def _finish(a: argparse.Namespace, wd: str, got: Path, have: set[str], rename: dict[str, str], info: str, what: str) -> int:  # fmt: skip
    """Check the job, rename into ``--out`` (nothing is written on failure)."""
    console = (
        _text((got / "solve_console.txt").read_bytes())
        if "solve_console.txt" in have
        else ""
    )
    if DONE not in console:
        print(f"FAILED {what}: the program did not complete", file=sys.stderr)
        return 1
    missing = sorted(set(rename) - have)
    if missing:
        print(f"FAILED {what}: no {', '.join(missing)} from the VM", file=sys.stderr)
        return 1
    final = got.parent / "final"
    final.mkdir()
    wd_scp = wd.replace("\\", "/")
    for src, dst in rename.items():
        if dst.endswith("_console.txt"):
            text = (
                _text((got / src).read_bytes())
                .replace(wd, "<work>")
                .replace(wd_scp, "<work>")
            )
            (final / dst).write_text(text, encoding="utf-8")
        else:
            shutil.copy2(got / src, final / dst)
    (final / "vm.txt").write_text(info, encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(final, a.out, dirs_exist_ok=True)
    print(f"OK {what}")
    return 0


def run_matrix(a: argparse.Namespace) -> int:
    wd = f"{a.rungtap}\\work\\equilibria\\gtap7\\{a.dataset}"
    with tempfile.TemporaryDirectory() as tmp:
        run_dir, tag = _prepare(a, Path(tmp) / "run")
        _fresh(a, wd)
        _put(
            sorted(p for p in run_dir.iterdir() if p.is_file()),
            a.host,
            wd.replace("\\", "/") + "/",
        )
        _, info = _ssh(a.host, _solve_script(a, wd, tag, a.levels != "none"))
        got = Path(tmp) / "got"
        if a.levels == "none":
            rename = {f"updated_{tag}.har": "updated.har", "decomp.har": "decomp.har",
                      "sl4dump.har": "sl4dump.har", f"{tag}.cmf": "run.cmf",
                      "solve_console.txt": "solve_console.txt",
                      "sltoht_console.txt": "sltoht_console.txt"}  # fmt: skip
            have = _fetch(a, wd, list(rename), got)
        else:
            # the levels folders of levels_job.py / gemsim_job.py levels6
            rename = {f"{tag}.cmf": "run.cmf", f"{tag}.sl4": "solution.sl4",
                      "sl4levels.har": "sl4levels.har", "solve_console.txt": "solve_console.txt",
                      "levels_console.txt": "levels_console.txt"}  # fmt: skip
            have = _fetch(a, wd, [f"{tag}.cmf", f"{tag}.sl4", "sl4dump.har", f"{tag}_levels.txt",
                                  "solve_console.txt", "levels_console.txt"], got)  # fmt: skip
            if {"sl4dump.har", f"{tag}_levels.txt"} <= have:
                _levels_har(a, got, six=a.levels == "six")
                have.add("sl4levels.har")
        return _finish(
            a,
            wd,
            got,
            have,
            rename,
            info,
            f"{PROGRAM} {a.dataset} {tag} levels={a.levels}",
        )


def _altertax_inputs(a: argparse.Namespace, run_dir: Path, altpar: Path) -> None:
    """altertax_job.py's parameters.prm, tms_rate10.shk and altertax.cmf (its
    functions, imported, not edited), the .cmf naming the auxiliary files gtapv7."""
    import altertax_job as alt  # ty: ignore[import-not-found]

    prm = run_dir / alt.PRM_NAME
    if a.parameters == "gams":
        prm.write_bytes(alt.gams_parameters(run_dir / "default.prm", altpar))
    else:
        shutil.copy2(altpar, prm)
    alt.check_parameters(prm, run_dir / "default.prm", a.parameters)
    base = read_har(run_dir / "basedata.har")
    (run_dir / alt.SHOCK_NAME).write_text(alt.shock_text(alt.tms_shock(base["VMSB"].array, base["VCIF"].array)), encoding="ascii")  # fmt: skip
    (run_dir / f"{alt.TAG}.cmf").write_text(alt.cmf_text(matrix.regions(run_dir), Path(PROGRAM)), encoding="ascii")  # fmt: skip


def run_altertax(a: argparse.Namespace) -> int:
    """altertax_job.py's job: altparv7.exe on the VM writes altertax.prm, the
    inputs are made here, gtapv7.exe and sltohta solve on the VM."""
    from equilibria.sources import dataset_dir

    tag = "altertax"
    wd = f"{a.rungtap}\\work\\equilibria\\altertax\\{a.dataset}"
    wd_scp = wd.replace("\\", "/")
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        run_dir.mkdir()
        for f in matrix.INPUT_FILES:
            shutil.copy2(dataset_dir(a.dataset) / f, run_dir / f)
        (run_dir / "altpar.cmf").write_text("aux files = altparv7 ;\nfile GTAPSETS = sets.har ;\nfile ALTERPAR = altertax.prm ;\n", encoding="ascii")  # fmt: skip
        _fresh(a, wd)
        _put([run_dir / "sets.har", run_dir / "altpar.cmf"], a.host, wd_scp + "/")
        _ssh(a.host, f"cd '{wd}'; Copy-Item '{a.rungtap}\\altparv7.axs','{a.rungtap}\\altparv7.axt' .;"
                     f" & '{a.rungtap}\\altparv7.exe' -cmf altpar.cmf *> altpar_console.txt")  # fmt: skip
        got = Path(tmp) / "got"
        first = _fetch(a, wd, ["altertax.prm", "altpar_console.txt"], got)
        if "altertax.prm" not in first:
            print(
                f"FAILED altertax {a.dataset}: altparv7 wrote no altertax.prm",
                file=sys.stderr,
            )
            return 1
        _altertax_inputs(a, run_dir, got / "altertax.prm")
        _put(
            sorted(
                p for p in run_dir.iterdir() if p.is_file() and p.name != "altpar.cmf"
            ),
            a.host,
            wd_scp + "/",
        )
        _, info = _ssh(a.host, _solve_script(a, wd, tag, levels=False))
        for f in ("parameters.prm", "tms_rate10.shk"):
            shutil.copy2(run_dir / f, got / f)
        rename = {f"updated_{tag}.har": "updated.har", "decomp.har": "decomp.har",
                  "sl4dump.har": "sl4dump.har", f"{tag}.cmf": "run.cmf",
                  "solve_console.txt": "solve_console.txt", "sltoht_console.txt": "sltoht_console.txt",
                  "summary.har": "summary.har", "volume.har": "volume.har",
                  "parameters.prm": "parameters.prm", "tms_rate10.shk": "tms_rate10.shk",
                  "altpar_console.txt": "altpar_console.txt"}  # fmt: skip
        have = first | {"parameters.prm", "tms_rate10.shk"} | _fetch(a, wd, [k for k in rename if k not in first and k not in ("parameters.prm", "tms_rate10.shk")], got)  # fmt: skip
        return _finish(
            a, wd, got, have, rename, info, f"altertax {a.dataset} {a.parameters}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("matrix", help="one run_gempack_matrix job")
    m.add_argument("--dataset", required=True)
    m.add_argument("--shock-pct", type=float, default=10.0)
    m.add_argument("--steps", default="8 16 32")
    m.add_argument("--rordelta", type=int, choices=(0, 1), required=True)
    m.add_argument("--levels", choices=("none", "plain", "six"), default="none",
                   help="plain: the sltoht levels folder; six: levels6 (D5)")  # fmt: skip
    t = sub.add_parser("altertax", help="one altertax_job.py job")
    t.add_argument("--dataset", required=True)
    t.add_argument("--parameters", required=True, choices=("rungtap", "gams"))
    for p in (m, t):
        p.add_argument("--host", required=True, help="user@vm, ssh with a key")
        p.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return run_matrix(a) if a.mode == "matrix" else run_altertax(a)


if __name__ == "__main__":
    raise SystemExit(main())

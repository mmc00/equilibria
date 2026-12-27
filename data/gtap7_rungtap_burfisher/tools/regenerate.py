"""Record the nus333 and 9x10 GEMPACK references with RunGTAP's programs (MAR-326).

Every record of data/gtap7/gempack/tools/regenerate_paper.py (groups book, gragg,
swap and their sltoht) and regenerate_altertax.py on these two datasets, with the
same folder, tool and variant, so ``reference()`` finds them. No GEMPACK licence:
burfisher_vm_job.py says how each is solved, vm_job.py altertax does the altertax ones.

    uv run python data/gtap7_rungtap_burfisher/tools/regenerate.py --host <user>@<vm> \\
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip [--only <folder> ...] \\
        [--parallel 4] [--dry-run]

A recorded folder is skipped; a failed job leaves no folder. A dump is made after the
solution it reads. The welfare fixture (sltoht_burfisher_gragg_welfare) is made last,
by the command in its own docstring.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
GTAP7 = DATA_ROOT / "gtap7"
JOB = TOOLS / "burfisher_vm_job.py"
STEPS = "8-16-32"
# the experiments recorded by regenerate_paper.py (ME4A and ME4B end in "Accuracy too
# low" with Gragg 2-4-6: no Gragg record)
BOOK = (
    "gtapuv7", "gtapv7", "me3a", "me3b", "me4a", "me4b", "me5", "me7a", "me7b",
    "me8", "me9a", "me9b", "me9c", "me9d", "tbl45a", "tbl45b", "tbl45c", "tbl46a",
    "tbl46b", "tbl46c", "tbl54a", "tbl54b", "tbl55", "tbl62a", "tbl62b", "tbl62c",
    "tbl63a", "tbl63b", "tbl64", "tbl65a", "tbl66", "tbl67", "tbl75a", "tbl75b",
    "tbl77", "tbl78", "tbl79", "tbl813", "tbl93",
)  # fmt: skip
BOOK_LEVELS = ("tbl45a", "me9c", "gtapv7")
GRAGG = tuple(sorted((set(BOOK) - {"me4a", "me4b"})
                     | {"altax", "closures", "me3c", "tbl53", "tbl65b", "tbl94"}))  # fmt: skip
SWAP = (*(("nus333", k) for k in range(1, 11)), ("9x10", 10))
SWAP_LEVELS = (("nus333", 10), ("9x10", 10))
NOTES = (
    "Solved on a Windows VM over ssh by RunGTAP 3.75's {programs}, no GEMPACK licence;"
    " the tool name is the one the record had before, so reference() finds it.{extra}"
    " The machine block is the Mac that ran write_source; vm.txt names the VM and the"
    " sha256 of the programs."
)


def _load(path: Path, key: str):
    spec = importlib.util.spec_from_file_location(key, path)
    assert spec and spec.loader
    sys.modules[key] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(a: argparse.Namespace, folder: Path, tool: str, variant: dict[str, object],
           solver: str, extra: str, inputs: dict[str, Path], job: list[str]) -> list[str]:  # fmt: skip
    """write_source.py recording one burfisher_vm_job.py job."""
    variants = [x for k, v in variant.items()
                for x in ("--variant", f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}")]  # fmt: skip
    dataset = folder.relative_to(GTAP7).parts[0]
    inputs = {"tools": TOOLS.parent, "vm_tools": DATA_ROOT / "gtap7_rungtap",
              "job_tools": GTAP7 / "gempack", **inputs}  # fmt: skip
    return [sys.executable, str(DATA_ROOT.parent / "scripts/dev/write_source.py"),
            "--data-root", str(DATA_ROOT), "--folder", str(folder), "--kind", "result",
            "--model", "gtap7", "--dataset", dataset, "--tool", tool,
            "--tool-version", "rungtap-3.75", *variants, "--phases", "shock",
            "--model-file", str(GTAP7 / "gempack_rungtap375"), "--data-dir", str(GTAP7 / dataset),
            *(x for k, p in inputs.items() for x in ("--input", f"{k}={p}")),
            "--external", f"rungtap.zip={a.rungtap_zip}@3.75-202205", "--solver", solver,
            "--notes", NOTES.format(programs=f"{solver}.exe", extra=extra),
            "--", sys.executable, str(JOB), *job, "--host", a.host, "--rungtap", a.rungtap,
            "--out", str(folder)]  # fmt: skip


def jobs(a: argparse.Namespace) -> tuple[dict[Path, list[str]], dict[Path, list[str]]]:
    """The commands by folder: the solutions, and the ones that read a solution."""
    nus, first, second = GTAP7 / "nus333", {}, {}
    was = " It was GEMSIM on a TAB with six levels added; no equation differed."
    six = (" The levels of y, qinv, rore, pinv, pva and pe are pre*(1+pct/100) from the percent"
           " changes, not GEMSIM on a TAB with those levels added.")  # fmt: skip
    for method, exps, tool in (("book", BOOK, "gempack"), ("gragg", GRAGG, "gemsim")):
        for exp in exps:
            suffix = "burfisher" if method == "book" else "burfisher_gragg"
            sol, dump = nus / f"{tool}_{suffix}" / exp, nus / f"sltoht_{suffix}" / exp
            v: dict[str, object] = {"experiment": exp, "method": method}
            program = "gtapv7" if exp == "gtapv7" else "gtapuv7"
            first[sol] = record(a, sol, tool, v, program, was if method == "gragg" else "", {},
                                ["burfisher", "--experiment", exp, "--method", method])  # fmt: skip
            levels = (
                "six"
                if method == "gragg"
                else "plain"
                if exp in BOOK_LEVELS
                else "none"
            )
            second[dump] = record(a, dump, "sltoht", v, "sltohta", six if levels == "six" else "",
                                  {"solution": sol},
                                  ["dump", "--solution", str(sol), "--levels", levels])  # fmt: skip
    for ds, k in SWAP:
        run = GTAP7 / ds / f"gempack_tm{k}_s{STEPS}_dpsaveswap"
        v = {"shock": k, "steps": STEPS, "closure": "dpsaveSwap"}
        job = ["swap", "--dataset", ds, "--shock", str(k)]
        first[run] = record(a, run, "gempack", v, "gtapv7", "", {}, job)
        if (ds, k) in SWAP_LEVELS:
            out, dump = (
                run.with_name(f"sltoht_tm{k}_s{STEPS}_dpsaveswap"),
                run / "sl4dump.har",
            )
            second[out] = record(a, out, "sltoht", v, "gtapv7", "", {"sl4dump": dump},
                                 [*job, "--sl4dump", str(dump)])  # fmt: skip
    vm = _load(
        DATA_ROOT / "gtap7_rungtap/tools/regenerate.py", "gtap7_rungtap_regenerate"
    )
    for ds in ("nus333", "9x10"):
        for par in ("rungtap", "gams"):
            v = {"mode": "altertax", "parameters": par, "shock": "tms-rate10",
                 "steps": STEPS, "closure": "altertax"}  # fmt: skip
            name = f"gempack_altertax-{par}_tms-rate10_s{STEPS}"
            job = vm.job_for(name, "gempack", v, ("shock",))
            first[GTAP7 / ds / name] = vm.command(ds, job, a)
    return first, second


def _run(folder: Path, command: list[str]) -> bool:
    if subprocess.run(command).returncode == 0:
        return True
    shutil.rmtree(folder, ignore_errors=True)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument("--rungtap-zip", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="folders relative to data/gtap7")
    ap.add_argument("--parallel", type=int, default=1, help="jobs at a time on the VM")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.rungtap_zip = a.rungtap_zip.expanduser().resolve()
    failed: list[str] = []
    for group in jobs(a):
        todo = {f: c for f, c in group.items()
                if (not a.only or str(f.relative_to(GTAP7)) in a.only)
                and not (f / "source.yaml").exists()}  # fmt: skip
        if a.dry_run:
            print(*(shlex.join(c) for c in todo.values()), sep="\n")
            continue
        # the altertax jobs of one dataset share a work folder on the VM
        alone = {f: c for f, c in todo.items() if "altertax" in f.name}
        with ThreadPoolExecutor(a.parallel) as pool:
            rest = [f for f in todo if f not in alone]
            done = dict(
                zip(rest, pool.map(lambda f: _run(f, todo[f]), rest), strict=True)
            )
        done |= {f: _run(f, c) for f, c in alone.items()}
        failed += [str(f.relative_to(GTAP7)) for f, ok in done.items() if not ok]
        print(f"{len(done)} job(s), failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

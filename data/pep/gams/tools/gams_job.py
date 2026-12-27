"""PEP-1-1, GAMS side: the two MCP results the Pyomo model is compared with.

``PEP-1-1_v2_1_mcp_solve.gms`` solves the base case and ``PEP-1-1_v2_1_mcp_sim1.gms``
the 25 % cut of the export tax; both solve ``/ALL/`` with PATH and end with an
``execute_unload`` of every symbol. They differ only in the shock line and in the
name of that GDX. GAMS 53 on the Mac, Demo licence.

    run         solve one experiment in a scratch folder, keep its GDX
    regenerate  record the model, the data and the two result folders through
                write_source.py; a recorded folder is skipped

    uv run python data/pep/gams/tools/gams_job.py regenerate --tool-version 53.5.0
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from equilibria.sources import DATA_ROOT, SOURCE_FILE

ROOT = Path(__file__).resolve().parents[4]
WRITE_SOURCE = ROOT / "scripts" / "dev" / "write_source.py"
MODEL = "pep"
DATASET = "pep2"
INPUTS = ("SAM-V2_0.gdx", "VAL_PAR.gdx")  # the names the .gms opens
RESULT = "results.gdx"
NOTE_FILE = "solve_note.txt"
# experiment: (the .gms, the GDX it unloads)
EXPERIMENTS = {
    "base": ("PEP-1-1_v2_1_mcp_solve.gms", "Results_mcp.gdx"),
    "export_tax_cut25": ("PEP-1-1_v2_1_mcp_sim1.gms", "Results_mcp_sim1.gdx"),
}
_RELEASE = re.compile(r"^GAMS (\d+\.\d+\.\d+)", re.M)
_BANNER = re.compile(r"GAMS Base Module (\d+\.\d+\.\d+)")
_STATUS = re.compile(r"^\*\*\*\* (SOLVER|MODEL) STATUS +(\d+) ", re.M)


def check_listing(listing: str, tool_version: str) -> list[str]:
    """Why a run does not count: its one solve must end normally and optimal."""
    problems = []
    m = _RELEASE.search(listing)
    if (m.group(1) if m else None) != tool_version:
        problems.append(f"the listing is not GAMS {tool_version}")
    statuses = _STATUS.findall(listing)
    if statuses != [("SOLVER", "1"), ("MODEL", "1")]:
        problems.append(f"not one normal, optimal solve: {statuses}")
    return problems


def run(args: argparse.Namespace) -> int:
    gms, unloaded = EXPERIMENTS[args.experiment]
    out: Path = args.out.resolve()
    with tempfile.TemporaryDirectory(prefix="pep_gams_") as tmp:
        wd = Path(tmp)
        for name in INPUTS:
            shutil.copy2(args.data_dir / name, wd / name)
        shutil.copy2(args.model_dir / gms, wd / gms)
        rc = subprocess.run(
            [args.gams, gms, "lo=2"], cwd=wd, capture_output=True, check=False
        ).returncode
        lst = (wd / gms).with_suffix(".lst")
        listing = lst.read_text(errors="replace") if lst.exists() else ""
        problems = [f"gams exited {rc}"] if rc != 0 else []
        problems += check_listing(listing, args.tool_version)
        if not (wd / unloaded).exists():
            problems.append(f"no {unloaded}")
        if problems:
            print("FAILED: " + "; ".join(problems), file=sys.stderr)
            return 1
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wd / unloaded, out / RESULT)
        (out / NOTE_FILE).write_text(
            f"{gms}: one solve, normal completion, optimal; {RESULT} is the "
            f"{unloaded} it unloads.\n"
        )
    print("OK")
    return 0


def _ws(*args: str) -> int:
    return subprocess.run(
        [sys.executable, str(WRITE_SOURCE), *args], check=False
    ).returncode


def regenerate(args: argparse.Namespace) -> int:
    banner = subprocess.run(
        [args.gams], capture_output=True, text=True, check=False
    ).stdout
    m = _BANNER.search(banner)
    if (m.group(1) if m else None) != args.tool_version:
        print(f"gams is not release {args.tool_version}", file=sys.stderr)
        return 1
    root: Path = args.data_root
    gams_dir, data = root / MODEL / "gams", root / MODEL / DATASET
    rc = 0
    if not (gams_dir / SOURCE_FILE).exists():
        rc |= _ws("--data-root", str(root), "--folder", str(gams_dir), "--kind",
                  "model", "--model", MODEL, "--no-run", "--source",
                  "PEP-1-1 v2.1 (Robichaud, Lemelin, Maisonnave and Decaluwe, "
                  "July 2013, CC BY-NC-SA 3.0) solved as an MCP; tools/gams_job.py "
                  "(this repo) runs it")  # fmt: skip
    if not (data / SOURCE_FILE).exists():
        rc |= _ws("--data-root", str(root), "--folder", str(data), "--kind", "data",
                  "--model", MODEL, "--dataset", DATASET, "--no-run", "--license",
                  "CC BY-NC-SA 3.0", "--source",
                  "the SAM and the parameters distributed with PEP-1-1 v2.1, the "
                  "same files as src/equilibria/templates/reference/pep2/data")  # fmt: skip
    for experiment in EXPERIMENTS:
        result = data / f"gams_mcp_{experiment}"
        if (result / SOURCE_FILE).exists():
            continue
        rc |= _ws("--data-root", str(root), "--folder", str(result), "--kind",
                  "result", "--model", MODEL, "--dataset", DATASET, "--tool", "gams",
                  "--tool-version", args.tool_version, "--variant", "form=mcp",
                  "--variant", f"experiment={experiment}", "--model-file",
                  str(gams_dir), "--data-dir", str(data), "--solver", "PATH",
                  "--notes-from", NOTE_FILE, "--", sys.executable,
                  str(Path(__file__).resolve()), "run", "--experiment", experiment,
                  "--model-dir", str(gams_dir), "--data-dir", str(data), "--out",
                  str(result), "--gams", args.gams, "--tool-version",
                  args.tool_version)  # fmt: skip
    return 1 if rc else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    one = sub.add_parser("run", help="solve one experiment, keep its GDX")
    one.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    one.add_argument("--model-dir", type=Path, required=True)
    one.add_argument("--data-dir", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--gams", default="gams")
    one.add_argument("--tool-version", required=True)
    reg = sub.add_parser("regenerate", help="record every folder via write_source")
    reg.add_argument("--data-root", type=Path, default=DATA_ROOT)
    reg.add_argument("--gams", default="gams")
    reg.add_argument("--tool-version", required=True)
    args = ap.parse_args(argv)
    return {"run": run, "regenerate": regenerate}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())

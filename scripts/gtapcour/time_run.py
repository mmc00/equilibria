"""Time one GTAPCOUR Command file on a database folder, ours on JAX.

The folder holds the database (``sets.har``, ``basedata.har``, ``default.prm``)
and the Command file with any HAR file it shocks from. The run is one Hermite
path (``parity.hermite_run``, 8 nodes by default), as the parity tests run it.
Prints the minutes, the peak memory, the linear solver and the machine, so the
time can be set beside GEMPACK's on the same machine::

    uv run --extra family python scripts/gtapcour/time_run.py <folder> [--cmf run.cmf]

The linear solver is MUMPS when PyMUMPS imports, else scipy's direct LU (the
usual case on Windows). Nothing from the folder is written or printed.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from equilibria.templates.gtapcour.parity import NODES


def peak_memory_gb() -> float:
    """Peak resident memory of this process, in GB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        process = ctypes.windll.kernel32.GetCurrentProcess()  # ty: ignore[unresolved-attribute]
        ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(c), c.cb)  # ty: ignore[unresolved-attribute]
        return c.PeakWorkingSetSize / 1e9
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6  # bytes / KB


def command_file(folder: Path, name: str | None) -> Path:
    """``folder/name``, or the one ``.cmf`` in ``folder``."""
    if name:
        return folder / name
    found = sorted(folder.glob("*.cmf"))
    if len(found) != 1:
        raise SystemExit(f"{len(found)} .cmf files in the folder: name one with --cmf")
    return found[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "folder", type=Path, help="database folder with the Command file"
    )
    parser.add_argument("--cmf", help="the Command file's name (default: the one .cmf)")
    parser.add_argument("--nodes", type=int, default=NODES, help="Hermite path nodes")
    args = parser.parse_args()

    from equilibria.templates.gtap6.recipe import _linsolve
    from equilibria.templates.gtapcour.cmf import read_cmf_run
    from equilibria.templates.gtapcour.data import load_gtapcour
    from equilibria.templates.gtapcour.parity import hermite_run

    folder = args.folder.expanduser().resolve()
    started = time.perf_counter()
    run = read_cmf_run(command_file(folder, args.cmf), load_gtapcour(folder))
    read = time.perf_counter()
    hermite_run(folder, "timed", nodes=args.nodes, run=run)
    done = time.perf_counter()
    print(json.dumps({
        "minutes": round((done - started) / 60, 2),
        "minutes_read": round((read - started) / 60, 2),
        "peak_gb": round(peak_memory_gb(), 2),
        "nodes": args.nodes,
        "linsolve": _linsolve(),
        "machine": platform.processor() or platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

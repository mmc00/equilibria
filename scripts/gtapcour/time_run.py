"""Time one GTAPCOUR Command file on a database folder, ours on JAX.

The folder holds the database (``sets.har``, ``basedata.har``, ``default.prm``)
and the Command file with any HAR file it shocks from. The run is one Hermite
path (``parity.hermite_run``, 8 nodes by default), as the parity tests run it.
Prints the minutes, the peak memory, the linear solver and the machine, so the
time can be set beside GEMPACK's on the same machine::

    uv run --extra family python scripts/gtapcour/time_run.py <folder> [--cmf run.cmf]
        [--reference <folder with sl4dump.har and updated.har>] [--zero-below CVR=1e-4]

A time counts only if the solution matches: ``--reference`` compares it with a
GEMPACK run of the same Command file (``parity.compare_run``, the parity tests'
tolerances), after the timed run and outside its minutes, and prints the
compared cells and every cell past the tolerance. ``--zero-below`` passes
``compare_run``'s ``zero_below`` (a Cournot header and its bound).

The linear solver is MUMPS when PyMUMPS imports, else scipy's direct LU (the
usual case on Windows). Nothing is written; without ``--reference`` nothing
from the folder is printed.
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

        # Declared types: by default ctypes passes the process handle as a 32-bit
        # int, which a 64-bit Windows reads as another handle, and the call fails.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # ty: ignore[unresolved-attribute]
        psapi = ctypes.WinDLL("psapi", use_last_error=True)  # ty: ignore[unresolved-attribute]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb
        ):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")  # ty: ignore[unresolved-attribute]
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


def zero_below(pairs: list[str]) -> dict[str, float]:
    """``["CVR=1e-4"]`` -> ``{"CVR": 1e-4}``."""
    out = {}
    for pair in pairs:
        name, sep, bound = pair.partition("=")
        if not sep:
            raise SystemExit(f"--zero-below {pair!r}: expected HEADER=BOUND")
        out[name.strip()] = float(bound)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "folder", type=Path, help="database folder with the Command file"
    )
    parser.add_argument("--cmf", help="the Command file's name (default: the one .cmf)")
    parser.add_argument("--nodes", type=int, default=NODES, help="Hermite path nodes")
    parser.add_argument(
        "--reference", type=Path, help="GEMPACK's sl4dump.har and updated.har"
    )
    parser.add_argument(
        "--zero-below", action="append", default=[], help="HEADER=BOUND, repeatable"
    )
    args = parser.parse_args()

    from equilibria.templates.gtap6.recipe import _linsolve
    from equilibria.templates.gtapcour.cmf import read_cmf_run
    from equilibria.templates.gtapcour.data import load_gtapcour
    from equilibria.templates.gtapcour.parity import compare_run, hermite_run

    folder = args.folder.expanduser().resolve()
    zeros = zero_below(args.zero_below)
    started = time.perf_counter()
    data = load_gtapcour(folder)
    run = read_cmf_run(command_file(folder, args.cmf), data)
    read = time.perf_counter()
    ours, values, ends = hermite_run(folder, "timed", nodes=args.nodes, run=run)
    done = time.perf_counter()
    if args.reference is not None:
        gaps = compare_run(ours, data, folder, "timed", values, ends, exceptions={},
                           reference=args.reference.expanduser().resolve(),
                           zero_below=zeros)  # fmt: skip
        over = gaps.over_tolerance()
        compared = sum(v.compared for v in gaps.by_var.values())
        print(f"reference: {compared} cells compared in {len(gaps.by_var)} variables, "
              f"{len(gaps.values)} value headers; {len(over)} past the tolerance")  # fmt: skip
        for line in over:
            print("  " + line)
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

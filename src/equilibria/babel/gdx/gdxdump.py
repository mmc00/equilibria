"""Helpers to run GAMS gdxdump from Python."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

_GDXDUMP_PARAM_CACHE: dict[tuple[str, str], dict[tuple[str, ...], float]] = {}
_GDXDUMP_SET_CACHE: dict[tuple[str, str], list[str]] = {}
_GDXDUMP_VAR_CACHE: dict[tuple[str, str], dict[tuple[str, ...], float]] = {}

_VARIABLE_LEVEL_PATTERN = re.compile(
    r"((?:'[^']*'\.)*'[^']*')\.(L|LO|UP)\s+(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)"
)


#: How many version components are compared. Padding to a fixed length keeps
#: the shorter tuple from winning: without it `53.5` sorted AFTER `53`,
#: because `(-53,)` < `(-53, -5)`.
_COMPONENTES_VERSION = 4


def _orden_de_version(directorio: str) -> tuple[int, tuple[int, ...]]:
    """Sort key for GAMS install directories.

    `Current` is the symlink to the active install and goes first. The rest are
    sorted by NUMERIC version, descending: sorting them as text puts "9"
    ahead of "53" and "48", which is exactly what we want to avoid.

    The digits are looked for in the directory name AND in its parent's,
    because the two conventions differ: macOS puts the version in the parent
    (`Versions/53/Resources`) and Linux in the name itself
    (`/opt/gams/gams48.1_x64`). Looking only at the parent left ALL Linux
    installs tied at "no version", in random order among
    themselves.
    """
    p = Path(directorio)
    if p.name == "Current" or p.parent.name == "Current":
        return (0, ())
    # The own name wins (Linux); if it has no digits, the parent's (macOS).
    digitos = re.findall(r"\d+", p.name) or re.findall(r"\d+", p.parent.name)
    partes = tuple(-int(d) for d in digitos[:_COMPONENTES_VERSION])
    relleno = partes + (0,) * (_COMPONENTES_VERSION - len(partes))
    return (1, relleno)


def locate_gdxdump() -> str | None:
    """Where `gdxdump`, the binary that reads GAMS .gdx files, is.

    It used to be an absolute path to GAMS 48 inside the PUBLISHED package: it
    worked on the author's Mac and on no other machine, and the licence server
    also stopped accepting v48 (HTTP 400, "Node ID for category 2 not
    defined"), so it stopped working there too.

    Order: `EQUILIBRIA_GDXDUMP` (explicit escape hatch) -> PATH -> the usual
    install paths, `Current` first and then numeric version, descending.
    `None` if not found: the caller decides whether to skip or fail.
    """
    if explicito := os.environ.get("EQUILIBRIA_GDXDUMP"):
        return explicito
    if en_path := shutil.which("gdxdump"):
        return en_path
    patrones = (
        "/Library/Frameworks/GAMS.framework/Versions/*/Resources",
        "/opt/gams/*",
        "/usr/local/gams/*",
        "C:/GAMS/*/*",
    )
    candidatos: list[str] = []
    for pat in patrones:
        candidatos.extend(glob.glob(pat))
    for d in sorted(candidatos, key=_orden_de_version):
        for nombre in ("gdxdump", "gdxdump.exe"):
            cand = Path(d) / nombre
            if cand.exists():
                return str(cand)
    return None


def read_parameter_with_gdxdump(
    gdx_path: Path,
    symbol_name: str,
) -> dict[tuple[str, ...], float]:
    key = (str(gdx_path), symbol_name)
    if key in _GDXDUMP_PARAM_CACHE:
        return _GDXDUMP_PARAM_CACHE[key]

    gdxdump = locate_gdxdump()
    if not gdxdump:
        _GDXDUMP_PARAM_CACHE[key] = {}
        return {}

    candidates = [symbol_name]
    upper = symbol_name.upper()
    if upper != symbol_name:
        candidates.append(upper)

    for candidate in candidates:
        parsed = _read_parameter_from_gdxdump(gdxdump, gdx_path, candidate)
        if parsed:
            _GDXDUMP_PARAM_CACHE[key] = parsed
            return parsed

    _GDXDUMP_PARAM_CACHE[key] = {}
    return {}


def read_variable_levels_with_gdxdump(
    gdx_path: Path,
    symbol_name: str,
) -> dict[tuple[str, ...], float]:
    key = (str(gdx_path), symbol_name)
    if key in _GDXDUMP_VAR_CACHE:
        return _GDXDUMP_VAR_CACHE[key]

    gdxdump = locate_gdxdump()
    if not gdxdump:
        _GDXDUMP_VAR_CACHE[key] = {}
        return {}

    candidates = [symbol_name]
    upper = symbol_name.upper()
    if upper != symbol_name:
        candidates.append(upper)

    for candidate in candidates:
        parsed = _read_variable_levels_from_gdxdump(gdxdump, gdx_path, candidate)
        if parsed:
            _GDXDUMP_VAR_CACHE[key] = parsed
            return parsed

    _GDXDUMP_VAR_CACHE[key] = {}
    return {}


def _read_variable_levels_from_gdxdump(
    gdxdump: str,
    gdx_path: Path,
    symbol_name: str,
) -> dict[tuple[str, ...], float]:
    try:
        proc = subprocess.run(
            [gdxdump, str(gdx_path), f"Symb={symbol_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}

    if proc.returncode != 0:
        return {}

    output = proc.stdout
    marker = f"Variable {symbol_name}"
    start = output.find(marker)
    if start == -1:
        return {}

    start_slash = output.find("/", start)
    end_slash = output.find("/;", start_slash)
    if start_slash == -1 or end_slash == -1:
        return {}

    body = output[start_slash + 1 : end_slash]
    return _parse_variable_body(body)


def _parse_variable_body(body: str) -> dict[tuple[str, ...], float]:
    entries: dict[tuple[str, ...], float] = {}

    for match in _VARIABLE_LEVEL_PATTERN.finditer(body):
        key_segment, attr, value_text = match.groups()
        if attr != "L":
            continue
        keys = tuple(re.findall(r"'([^']*)'", key_segment))
        if not keys:
            continue
        try:
            value = float(value_text)
        except ValueError:
            continue
        entries[keys] = value

    return entries


def _read_parameter_from_gdxdump(
    gdxdump: str,
    gdx_path: Path,
    symbol_name: str,
) -> dict[tuple[str, ...], float]:
    # Try CSV format first (more reliable parsing)
    try:
        proc = subprocess.run(
            [gdxdump, str(gdx_path), f"Symb={symbol_name}", "format=csv"],
            capture_output=True,
            text=True,
            check=False,
        )

        if proc.returncode == 0 and proc.stdout:
            # Parse CSV format
            entries = _parse_csv_parameter(proc.stdout)
            if entries:
                return entries
    except FileNotFoundError:
        return {}

    # Fallback to standard format
    try:
        proc = subprocess.run(
            [gdxdump, str(gdx_path), f"Symb={symbol_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}

    if proc.returncode != 0:
        return {}

    output = proc.stdout
    marker = f"Parameter {symbol_name}"
    start = output.find(marker)
    if start == -1:
        return {}

    start_slash = output.find("/", start)
    end_slash = output.find("/;", start_slash)
    if start_slash == -1 or end_slash == -1:
        return {}

    body = output[start_slash + 1 : end_slash]
    return _parse_gdxdump_parameter_body(body)


def read_set_with_gdxdump(gdx_path: Path, set_name: str) -> list[str]:
    key = (str(gdx_path), set_name)
    if key in _GDXDUMP_SET_CACHE:
        return _GDXDUMP_SET_CACHE[key]

    gdxdump = locate_gdxdump()
    if not gdxdump:
        _GDXDUMP_SET_CACHE[key] = []
        return []

    try:
        proc = subprocess.run(
            [gdxdump, str(gdx_path), f"Symb={set_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        _GDXDUMP_SET_CACHE[key] = []
        return []

    if proc.returncode != 0:
        _GDXDUMP_SET_CACHE[key] = []
        return []

    output = proc.stdout
    marker = f"Set {set_name}"
    start = output.find(marker)
    if start == -1:
        _GDXDUMP_SET_CACHE[key] = []
        return []

    start_slash = output.find("/", start)
    end_slash = output.find("/;", start_slash)
    if start_slash == -1 or end_slash == -1:
        _GDXDUMP_SET_CACHE[key] = []
        return []

    body = output[start_slash + 1 : end_slash]
    entries = re.findall(r"'([^']*)'", body)
    _GDXDUMP_SET_CACHE[key] = entries
    return entries


def _parse_gdxdump_parameter_body(body: str) -> dict[tuple[str, ...], float]:
    entries: dict[tuple[str, ...], float] = {}
    fragments = []
    current = []
    in_quote = False

    for char in body:
        if char == "'":
            in_quote = not in_quote
        if char == "," and not in_quote:
            part = "".join(current).strip()
            if part:
                fragments.append(part)
            current = []
            continue
        current.append(char)

    trailing = "".join(current).strip()
    if trailing:
        fragments.append(trailing)

    for entry in fragments:
        entry = entry.strip()
        if not entry:
            continue
        match = re.search(r"(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)$", entry)
        if not match:
            continue
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        key_part = entry[: match.start()].strip()
        keys = tuple(re.findall(r"'([^']*)'", key_part))
        if not keys:
            continue
        entries[keys] = value

    return entries


def _parse_csv_parameter(csv_output: str) -> dict[tuple[str, ...], float]:
    """Parse CSV format output from gdxdump.

    Expected format:
    "Dim1","Dim2","Val"
    "key1","key2",1.23
    """
    import csv
    import io

    entries: dict[tuple[str, ...], float] = {}

    reader = csv.reader(io.StringIO(csv_output))
    header = next(reader, None)
    if not header:
        return {}

    # Find value column (usually last, named "Val" or "Value")
    val_idx = len(header) - 1
    for i, col in enumerate(header):
        if col.lower() in ("val", "value"):
            val_idx = i
            break

    # All columns before value column are keys
    key_indices = list(range(val_idx))

    for row in reader:
        if len(row) <= val_idx:
            continue

        try:
            value = float(row[val_idx])
        except (ValueError, IndexError):
            continue

        keys = tuple(row[i] for i in key_indices if i < len(row))
        if keys:
            entries[keys] = value

    return entries

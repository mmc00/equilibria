"""pymumps loads before JAX on Windows, where loading it later can deadlock (jax 0.12.2)."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from equilibria.family import _mumps_first

FAMILY = Path(_mumps_first.__file__).parent


@pytest.mark.parametrize(("platform", "loads"), [("win32", ["mumps"]), ("linux", [])])
def test_loads_mumps_on_windows_only(monkeypatch, platform, loads):
    asked = []
    monkeypatch.setattr(importlib, "import_module", asked.append)
    _mumps_first.load(platform)
    assert asked == loads


def test_a_broken_pymumps_does_not_stop_the_import(monkeypatch):
    def broken(name):
        raise OSError("DLL load failed")

    monkeypatch.setattr(importlib, "import_module", broken)
    _mumps_first.load("win32")


def test_every_module_that_imports_jax_loads_mumps_first():
    checked = 0
    for path in FAMILY.rglob("*.py"):
        seen = False
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom) and node.module == "equilibria.family":
                seen = seen or any(a.name == "_mumps_first" for a in node.names)
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if any(n.split(".")[0] == "jax" for n in names):
                assert seen, f"{path.name} imports jax before _mumps_first"
                checked += 1
                break
    assert checked >= 2

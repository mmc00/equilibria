"""ParityAdapter protocol and the registry of templates that have one.

An adapter knows a template's cases (dataset, scenario), runs one on the common
driver and gives back plain numbers (a ``Point``), so ``triage.py`` and ``probe.py``
never touch a model.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Protocol


class ParityAdapter(Protocol):
    def __init__(self, backend: str = "pyomo") -> None: ...

    def enumerate_combinations(self) -> list[tuple[str, str]]: ...

    def period(self, dataset: str, scenario: str) -> str: ...

    def solved_point(self, dataset: str, scenario: str) -> Any: ...

    def start_point(self, dataset: str, scenario: str) -> Any: ...

    def calibrated_params(self, dataset: str, scenario: str) -> dict[str, dict]: ...

    def reference_gdx(self, dataset: str, scenario: str) -> Path: ...

    def load_reference(
        self, gdx: Path, dataset: str, scenario: str
    ) -> dict[str, dict[tuple, float]]: ...

    def unsolved(self, dataset: str, scenario: str) -> frozenset[str]: ...

    def lookup(self, point: Any) -> Any: ...


class AdapterRegistry:
    """Template name -> adapter class (``module:class``, beside this file)."""

    _IMPORT_PATHS: dict[str, str] = {"gtap": "gtap_adapter:GTAPParityAdapter"}

    @classmethod
    def get(cls, template_name: str) -> type:
        if template_name not in cls._IMPORT_PATHS:
            raise KeyError(
                f"Unknown template '{template_name}'. "
                f"Known: {sorted(cls._IMPORT_PATHS)}"
            )
        module, class_name = cls._IMPORT_PATHS[template_name].split(":")
        return getattr(importlib.import_module(module), class_name)

    @classmethod
    def list_templates(cls) -> list[str]:
        return sorted(cls._IMPORT_PATHS)

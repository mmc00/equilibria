"""What ``show`` gives back: the equations of a block, ready to print."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ShownEquation:
    """One equation. ``cases`` maps the condition of each other form to its LaTeX."""

    name: str
    latex: str
    cases: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    untranslated: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EquationsView:
    title: str
    equations: list[ShownEquation]

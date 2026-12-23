"""The panel ``equilibria doctor`` and ``doctor.diagnose`` print."""

from __future__ import annotations

from collections.abc import Sequence

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from equilibria.doctor.dependencies import MISSING, OK, Check

# Same palette as equilibria.report.summary.
_G, _G2, _G3, _WARN, _RED = "#00ff41", "#00c832", "#008f11", "#d4ff00", "#ff3b3b"


def print_checks(checks: Sequence[Check], *, heading: str, bad: str) -> None:
    """Print ``checks`` as a table; ``bad`` is the word for the MISSING ones, both
    their tag (first four letters) and the count in the title."""
    tags = {OK: ("[ OK ]", _G), MISSING: (f"[{bad[:4]}]", _RED)}
    t = Table(
        box=box.SQUARE,
        border_style=_G3,
        header_style=f"bold {_G}",
        expand=True,
        style=_G2,
    )
    t.add_column("CHECK")
    t.add_column("STATUS", justify="center")
    t.add_column(
        "DETAIL", overflow="fold"
    )  # fold, not "…": paths and URLs are copied from here
    for c in checks:
        tag, color = tags.get(c.status, ("[WARN]", _WARN))
        detail = Text(c.detail)
        if c.fix:
            detail.append(f"\nfix: {c.fix}", style=_G3)
        t.add_row(Text(c.name), Text(tag, style=f"bold {color}"), detail)

    n = sum(c.status == MISSING for c in checks)
    title, color = ("ALL SET", _G) if not n else (f"{n} {bad}", _RED)
    Console(soft_wrap=False).print(
        Panel(
            Group(Text(heading, style=f"bold {_G}"), t),
            box=box.DOUBLE,
            border_style=color,
            title=f"[bold {color}] {title} [/]",
            padding=(0, 1),
        )
    )

"""``load``: MANAGE's data, read from a recorded GAMS run."""

from __future__ import annotations

import os
from pathlib import Path

from equilibria.templates.manage.data import ManageData, load_bau
from equilibria.templates.manage.template import _default_bau

FILE = "GHA_BaU.gdx"


def load(source: str | os.PathLike | None = None) -> ManageData:
    """The data of a MANAGE run (solve units), read from its ``GHA_BaU.gdx``.

    ``source`` is that file, or a folder that holds it; ``None`` is the recorded
    Ghana run (``reference("gha_gtap9", "gams", ...)``, the one ``ManageTemplate()``
    reads; pass the file as ``ManageTemplate(bau_path=...)`` to build on another).
    A missing file is a ``FileNotFoundError`` that names the folder and the file.
    """
    path = _default_bau() if source is None else Path(source)
    if path.suffix.lower() != ".gdx":
        path = path / FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.parent} has no {path.name} (needed to load MANAGE)"
        )
    return load_bau(path)

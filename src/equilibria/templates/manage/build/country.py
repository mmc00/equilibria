"""``build_country``: MANAGE's data for a country of GTAP 9, with no GAMS.

The steps are the ones of the World Bank: the SAM of GTAP adapted to the model
(``build.sam``), what is beside it (``build.bridge``) and the base year (``build.initial``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from functools import cache
from pathlib import Path
from urllib.request import urlopen

import equilibria
from equilibria.sam_tools.gtap import GTAPDatabase
from equilibria.sources import DATA_ROOT, sha256_file
from equilibria.templates.manage.build.bridge import bridge
from equilibria.templates.manage.build.emissions import WASTE_SECTORS
from equilibria.templates.manage.build.initial import LAST_YEAR, calibrate_country
from equilibria.templates.manage.build.sam import (
    SAMOptions,
    adapt,
    balance,
    foreign_debt,
)
from equilibria.templates.manage.data import SAVED, MANAGEData, load_manage, save_built

#: The data of the World Bank's program: file -> its SHA-256. The files are not in the
#: package (26 MB): they are downloaded once from the repository.
FILES = {
    "gtapData9.gdx": "ac1761a243d2953f533916ba84ace5c9cb19f7356408c6b0fa6c88c8e7f3cdc5",
    "ghg.gdx": "85eeead3479f1cef9dec91f3005fbbc6b7c4993558aed36d10eaf4a1d4d8e460",
    "unPop.gdx": "b06f353d9ed07d84a6e40b5cd1da0f68e0e08f3b9fa1d37a53822cb7a03a2492",
    "faoProd.gdx": "8c5e5bc090d86a7cec8d40acd5acd30372cb3897035283a7ce544872ccb7d214",
    "MFMODgdp.gdx": "7345ed651a34b9ba520492c635db832b3d165c82caed078e957fcd9b429be4c4",
    "debtData.gdx": "c6add9779ed184cb1a24281f6981586dea2da41dfb9957cc4b67835cfa0b1b61",
}
URL = "https://raw.githubusercontent.com/mmc00/equilibria/main/data/manage/gams/dat/"
_PACKAGE = Path(equilibria.__file__).parent


def cache_folder() -> Path:
    """Where the downloads and the countries are kept: ``$EQUILIBRIA_MANAGE_CACHE``, else
    ``~/.cache/equilibria/manage``."""
    own = os.environ.get("EQUILIBRIA_MANAGE_CACHE")
    return Path(own) if own else Path.home() / ".cache/equilibria/manage"


def data_folder() -> Path:
    """The folder with ``FILES``: the repository's, else the downloads, complete."""
    repository = DATA_ROOT / "manage/gams/dat"
    if all((repository / name).is_file() for name in FILES):
        return repository
    folder = cache_folder() / "gtap9"
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        if not (folder / name).is_file():
            _download(name, digest, folder)
    return folder


def _download(name: str, digest: str, folder: Path) -> None:
    try:
        with urlopen(URL + name, timeout=60) as answer:
            content = answer.read()
    except OSError as error:
        raise OSError(
            f"{name} could not be downloaded from {URL}: {error}. With no network, copy "
            f"the files {', '.join(FILES)} to {folder}"
        ) from error
    if hashlib.sha256(content).hexdigest() != digest:
        raise OSError(f"{URL}{name} is not the file this version expects")
    half = folder / f"{name}.{os.getpid()}"
    half.write_bytes(content)
    half.replace(folder / name)


def settings_folder() -> Path:
    """The settings common to every country: the package's copy, else the repository's."""
    bundled = _PACKAGE / "_bundled/manage/gtap9_settings"
    return bundled if bundled.is_dir() else DATA_ROOT / "manage/gtap9_settings"


@cache
def _database(path: Path) -> GTAPDatabase:
    return GTAPDatabase(path)


def _fingerprint(
    region: str, last_year: int, options: SAMOptions, waste: str, vintages: bool
) -> str:
    """Of all a country depends on: what is asked, the data and this code."""
    code = sorted(Path(__file__).parent.glob("*.py"))
    code.append(_PACKAGE / "sam_tools/gtap.py")
    settings = [settings_folder() / n for n in ("settings.gdx", "cde.csv")]
    asked = [region, last_year, asdict(options), waste, vintages]
    asked += [equilibria.__version__, FILES]
    parts = [json.dumps(asked, sort_keys=True), *map(sha256_file, (*code, *settings))]
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:16]


def build_country(
    region: str,
    last_year: int = LAST_YEAR,
    options: SAMOptions | None = None,
    waste: str = WASTE_SECTORS[0],
    vintages: bool = False,
) -> MANAGEData:
    """MANAGE's data for ``region``, a GTAP 9 code such as ``"COL"``, from 2014 to
    ``last_year``: what ``load`` gives for the countries that come from GAMS. The result is
    kept (``cache_folder``), so a second call only reads it.

    ``options`` are the assumptions about debt and factor income (``SAMOptions``). ``waste``
    is the sector that takes the national inventory of waste: ``"osg"``, public services,
    where GTAP has its methane, or ``"wtr"``, water, as the World Bank's program.

    ``vintages=True`` is old and new capital: the one of last year stays in its activity and
    only the new one moves. Without it all capital moves. As with data of your own
    (``project``), a policy needs its baseline run first."""
    options = options or SAMOptions()
    folder = data_folder()
    data = _database(folder / "gtapData9.gdx")
    region = data.region(region)
    mark = _fingerprint(region, last_year, options, waste, vintages)
    kept = cache_folder() / f"{region}_{last_year}_{mark}{SAVED}"
    if not kept.is_file():
        debt = foreign_debt(folder / "debtData.gdx", region)
        adapted = adapt(data, region, debt, options)
        given = bridge(
            data, region, adapted, balance(adapted), debt, folder, settings_folder(), options
        )  # fmt: skip
        found = calibrate_country(
            given,
            folder / "gtapData9.gdx",
            folder / "ghg.gdx",
            last_year,
            waste,
            vintages,
        )
        save_built(found, kept)
    return load_manage(kept)

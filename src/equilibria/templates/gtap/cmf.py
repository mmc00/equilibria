"""The recorded GEMSIM runs of GTAP v7 and what each ``run.cmf`` says.

``experiments(dataset)`` lists the Gragg runs recorded under ``data/`` (``kind:
result``, ``model: gtap7``, ``tool: gemsim``, ``method: gragg``); ``read_cmf`` reads
one run's command file: its parameter file, its closure as a ``GTAPClosureConfig``
and its shock in GEMPACK names (``equilibria.gtap.shock`` takes it as it is).

Only what the door can express is read: RunGTAP's standard ``Exogenous`` list, the
unemployment swap ``qe(f,r) = pebfactreal(f,r)`` and shock lines with a number or
``uniform``. Anything else (another swap, another ``Exogenous`` list, ``target%``,
``rate%``, ``from file``) is a ``NotImplementedError`` that names it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from equilibria.sources import dataset_dir, iter_sources, load_source, reference
from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
from equilibria.templates.gtap.instrument_names import gempack_instruments

# RunGTAP's standard GTAPv7 closure: the Exogenous list of 40 of the 43 Burfisher
# runs of nus333 (data/gtap7/nus333/gemsim_burfisher_gragg/*/run.cmf).
STANDARD_EXOGENOUS = frozenset(
    [
        "pop",
        "psaveslack",
        "pfactwld",
        "profitslack",
        "incomeslack",
        "endwslack",
        "cgdslack",
        "tradslack",
        "ams",
        "atm",
        "atf",
        "ats",
        "atd",
        "aosec",
        "aoreg",
        "avasec",
        "avareg",
        "aintsec",
        "aintreg",
        "aintall",
        "afcom",
        "afsec",
        "afreg",
        "afecom",
        "afesec",
        "afereg",
        "aoall",
        "afall",
        "afeall",
        "au",
        "dppriv",
        "dpgov",
        "dpsave",
        "to",
        "tinc",
        "tpreg",
        "tm",
        "tms",
        "tx",
        "txs",
        "qe",
        "qesf",
        "atall",
        "avaall",
        "tfe",
        "tfd",
        "tfm",
        "tgd",
        "tgm",
        "tpdall",
        "tpmall",
        "tid",
        "tim",
    ]
)
_GEMPACK_SET = {"REG": "r", "COMM": "i", "ACTS": "a", "ENDW": "f", "MARG": "m"}
_UNEMP = re.compile(
    r'qe\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)\s*=\s*'
    r'pebfactreal\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)',
    re.I,
)
_SHOCK = re.compile(r"^\s*shock\s+(\w+)\s*(?:\(([^)]*)\))?\s*=\s*(.*?)\s*$", re.I)
_NUMBER = re.compile(r"^(uniform\s+)?(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)$", re.I)


@dataclass(frozen=True)
class RecordedRun:
    """One recorded run: ``prm`` (file name as in the dataset folder), ``closure`` and
    ``shock`` (``{GEMPACK variable: {cell: %}}``)."""

    prm: str
    closure: GTAPClosureConfig
    shock: dict[str, dict[tuple[str, ...], float]]


def experiments(dataset: str) -> list[str]:
    """The experiments of ``dataset`` recorded with GEMSIM (Gragg), sorted."""
    return sorted(
        {
            str(r.variant["experiment"])
            for r in iter_sources()
            if r.kind == "result"
            and r.model == "gtap7"
            and r.dataset == dataset
            and r.tool == "gemsim"
            and r.variant.get("method") == "gragg"
        }
    )


def run_dir(dataset: str, experiment: str) -> Path:
    """The folder of a recorded run (``run.cmf``, ``solution.sl4``, ``updated.har``)."""
    return reference(dataset, "gemsim", experiment=experiment, method="gragg")


def read_cmf(folder: Path, params: Any) -> RecordedRun:
    """What the ``run.cmf`` of ``folder`` runs, on ``params`` (its sets spell the labels
    and spread a set name or a ``uniform``)."""
    text = _statements(folder / "run.cmf")
    exogenous = _block(text, "exogenous")
    if set(exogenous) != STANDARD_EXOGENOUS:
        extra = sorted(set(exogenous) - STANDARD_EXOGENOUS)
        missing = sorted(STANDARD_EXOGENOUS - set(exogenous))
        raise NotImplementedError(
            f"{folder.name}: an Exogenous list that is not RunGTAP's standard one "
            f"(extra {extra}, missing {missing}); the door has no closure for it"
        )
    wage: dict[str, list[str]] = {}
    for swap in _lines(text, "swap"):
        m = _UNEMP.fullmatch(swap)
        if m is None or (m[1].lower(), m[2].lower()) != (m[3].lower(), m[4].lower()):
            raise NotImplementedError(
                f"{folder.name}: 'swap {swap}' has no named closure in the door "
                "(only qe(f,r) = pebfactreal(f,r), ClosureConfig.unemp)"
            )
        wage.setdefault(_spell(m[1], params.sets.f, "ENDW"), []).append(
            _spell(m[2], params.sets.r, "REG")
        )
    closure = (
        GTAPClosureConfig.unemp(wage) if wage else GTAPClosureConfig.gtap_default()
    )
    shock: dict[str, dict[tuple[str, ...], float]] = {}
    for line in _lines(text, "shock", keep_keyword=True):
        name, cells, pct = _shock_line(line, params, folder.name)
        shock.setdefault(name, {}).update(dict.fromkeys(cells, pct))
    return RecordedRun(prm=_prm(folder, text), closure=closure, shock=shock)


def _statements(path: Path) -> str:
    """The command file without ``!`` comments (GEMSIM on Windows may write UTF-16)."""
    raw = path.read_bytes()
    utf16 = raw[:2] in (b"\xff\xfe", b"\xfe\xff")
    text = raw.decode("utf-16" if utf16 else "utf-8", errors="replace")
    return "\n".join(line.split("!", 1)[0] for line in text.splitlines())


def _block(text: str, keyword: str) -> list[str]:
    m = re.search(rf"(?ims)^\s*{keyword}\b(.*?);", text)
    return m.group(1).lower().split() if m else []


def _lines(text: str, keyword: str, *, keep_keyword: bool = False) -> list[str]:
    """Every ``keyword ...;`` statement, without the ``;`` (and the keyword)."""
    found = re.findall(rf"(?ims)^\s*({keyword}\b.*?);", text)
    if keep_keyword:
        return [" ".join(f.split()) for f in found]
    return [" ".join(f.split()[1:]) for f in found]


def _shock_line(
    line: str, params: Any, run: str
) -> tuple[str, list[tuple[str, ...]], float]:
    m = _SHOCK.match(line)
    rows = gempack_instruments()
    value = _NUMBER.match(m[3]) if m else None
    if m is None or value is None:
        raise NotImplementedError(
            f"{run}: '{line}': only a number or 'uniform x' can be read "
            "(target%, rate%, 'from file' and 'select from' are not)"
        )
    name = m[1].lower()
    row = rows.get(name)
    if row is None or row.index is None:
        raise NotImplementedError(
            f"{run}: '{line}': {name} is not a shockable instrument"
        )
    args = [a.strip() for a in m[2].split(",")] if m[2] else []
    if args and len(args) != len(row.dims):
        raise NotImplementedError(f"{run}: '{line}': {name} is over {row.dims}")
    choices = []
    for k, d in enumerate(row.dims):
        members = list(getattr(params.sets, _GEMPACK_SET[d]))
        arg = args[k] if args else d
        if arg.startswith('"'):
            choices.append([_spell(arg.strip('"'), members, d)])
        elif arg.upper() == d:
            choices.append(members)
        else:
            raise NotImplementedError(f"{run}: '{line}': set {arg!r} is not {d}")
    cells: list[tuple[str, ...]] = [()]
    for options in choices:
        cells = [c + (x,) for c in cells for x in options]
    return name, cells, float(value[2])


def _spell(label: str, members: Any, set_name: str) -> str:
    spelt = {str(m).lower(): str(m) for m in members}
    if label.lower() not in spelt:
        raise ValueError(f"{label!r} is not in {set_name} {list(spelt.values())}")
    return spelt[label.lower()]


def _prm(folder: Path, text: str) -> str:
    """The parameter file of the run, spelt as in the dataset folder."""
    m = re.search(r"(?im)^\s*file\s+gtapparm\s*=\s*\"?([^\";]+)\"?\s*;", text)
    named = m.group(1).strip() if m else "default.prm"
    record = load_source(folder)
    data = dataset_dir(str(record.dataset))
    by_lower = {p.name.lower(): p.name for p in data.glob("*.prm")}
    if named.lower() not in by_lower:
        raise FileNotFoundError(f"{folder.name}: {named} is not in {data}")
    return by_lower[named.lower()]

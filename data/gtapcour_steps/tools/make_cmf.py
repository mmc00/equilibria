"""The five GTAPCOUR FTA jobs at Gragg 40-80-120 (MAR-274).

Each cmf/gtapcour_28x3/<experiment>.cmf is gtapcour_shocks's .cmf of the same
experiment with one line changed: ``steps = 20 40 60;`` becomes
``steps = 40 80 120;``. The FTA runs move qxs(sgp,EU,MOR) by +3714 %; at
20-40-60 GEMPACK's own step error there is 5.4e-3 points (RunGTAP's
gtapcour.exe at 40-80-120 moves it by that much), more than the levels
template's gap, so these runs are also recorded at 40-80-120. Kept in their
own folder so that no existing record's hashed inputs change.

    uv run python data/gtapcour_steps/tools/make_cmf.py
"""

from __future__ import annotations

from pathlib import Path

from equilibria.sources import DATA_ROOT

EXPERIMENTS: tuple[str, ...] = ("ftenfenr", "ftenfetr", "ftnefenr", "ftnefetr",
                                "ftneuntr")  # fmt: skip
SOURCE = DATA_ROOT / "gtapcour_shocks" / "cmf" / "gtapcour_28x3"
CMF_DIR = Path(__file__).resolve().parents[1] / "cmf" / "gtapcour_28x3"
OLD, NEW = "steps = 20 40 60;", "steps = 40 80 120;"


def write(exp: str) -> Path:
    text = (SOURCE / f"{exp}.cmf").read_bytes().decode("ascii")  # CRLF kept
    lines = text.splitlines(keepends=True)
    hits = [k for k, line in enumerate(lines) if line.strip() == OLD]
    if len(hits) != 1:
        raise ValueError(f"{exp}: expected one {OLD!r} line, found {len(hits)}")
    lines[hits[0]] = lines[hits[0]].replace(OLD, NEW)
    out = CMF_DIR / f"{exp}.cmf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes("".join(lines).encode("ascii"))
    return out


if __name__ == "__main__":
    for e in EXPERIMENTS:
        print(write(e).relative_to(DATA_ROOT))

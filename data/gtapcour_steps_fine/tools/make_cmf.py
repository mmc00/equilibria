"""The five GTAPCOUR FTA jobs at Gragg 80-160-240 and 160-320-480 (MAR-339).

Each cmf/gtapcour_28x3/<tag>/<experiment>.cmf is gtapcour_shocks's .cmf of the
same experiment with one line changed: ``steps = 20 40 60;`` becomes the steps
of ``tag``. With gtapcour_steps's 40-80-120 records they show how GEMPACK's
result on the FTA runs moves as the steps double: at 20-40-60 its step error on
qxs(sgp,EU,MOR) (+3714 %) is about 5e-3 points; from 40-80-120 on it no longer
falls and moves by up to about 4e-3 points around the levels template's value,
a floor of about 1e-6 relative that GEMPACK's single-precision data explain.
Kept in their own folder so that no existing record's hashed inputs change.

    uv run python data/gtapcour_steps_fine/tools/make_cmf.py
"""

from __future__ import annotations

from pathlib import Path

from equilibria.sources import DATA_ROOT

EXPERIMENTS: tuple[str, ...] = ("ftenfenr", "ftenfetr", "ftnefenr", "ftnefetr",
                                "ftneuntr")  # fmt: skip
STEPS: dict[str, str] = {"gragg80": "80 160 240", "gragg160": "160 320 480"}
SOURCE = DATA_ROOT / "gtapcour_shocks" / "cmf" / "gtapcour_28x3"
CMF_DIR = Path(__file__).resolve().parents[1] / "cmf" / "gtapcour_28x3"
OLD = "steps = 20 40 60;"


def cmf_dir(tag: str) -> Path:
    return CMF_DIR / tag


def write(exp: str, tag: str) -> Path:
    text = (SOURCE / f"{exp}.cmf").read_bytes().decode("ascii")  # CRLF kept
    lines = text.splitlines(keepends=True)
    hits = [k for k, line in enumerate(lines) if line.strip() == OLD]
    if len(hits) != 1:
        raise ValueError(f"{exp}: expected one {OLD!r} line, found {len(hits)}")
    lines[hits[0]] = lines[hits[0]].replace(OLD, f"steps = {STEPS[tag]};")
    out = cmf_dir(tag) / f"{exp}.cmf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes("".join(lines).encode("ascii"))
    return out


if __name__ == "__main__":
    for t in STEPS:
        for e in EXPERIMENTS:
            print(write(e, t).relative_to(DATA_ROOT))

"""``show`` in an installed package, where there is no ``data/`` folder (MAR-329)."""

import re
import shutil
from pathlib import Path

import pytest

from equilibria import datasets, sources
from equilibria.equations import compare, show
from equilibria.equations.models import gtap7

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def no_cache():
    caches = (gtap7._sample, gtap7._describe)
    for f in caches:
        f.cache_clear()
    yield
    for f in caches:
        f.cache_clear()


@pytest.mark.usefixtures("no_cache")
def test_show_works_from_the_wheel_files(tmp_path, monkeypatch):
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[tool.hatch.build.targets.wheel.force-include]")[1]
    shipped = dict(re.findall(r'^"(.+)" = "(.+)"$', section, re.M))
    assert "data/gtap7/nus333/sets.har" in shipped
    for source, target in shipped.items():
        out = tmp_path / target
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, out)

    def no_data(*_args, **_kwargs):
        raise AssertionError("it reads the data/ folder, which the wheel does not have")

    monkeypatch.setattr(datasets, "_PACKAGE_DIR", tmp_path / "equilibria")
    monkeypatch.setattr(datasets, "dataset_dir", no_data)
    monkeypatch.setattr(sources, "dataset_dir", no_data)
    for names in ("code", "gams", "gempack"):
        assert len(show("gtap7:production", names=names).equations) == 10
    assert compare("gtap7:production", "manage:production").pairs


def test_the_guide_prints_what_show_gives():
    page = (ROOT / "docs/site/guide/equations.md").read_text(encoding="utf-8")
    for names in ("code", "gempack"):
        by_name = {e.name: e for e in show("gtap7:production", names=names).equations}
        assert by_name["eq_va"].latex in page
    for condition in gtap7.CASES.values():
        assert condition in page


def test_the_guide_prints_what_compare_gives():
    page = (ROOT / "docs/site/guide/equations.md").read_text(encoding="utf-8")
    (pair,) = compare("gtap7:eq_va", "manage:e_xfac").pairs
    assert pair.left.latex in page
    assert pair.right.latex in page
    for difference in pair.differences:
        assert f"- {difference}\n" in page
